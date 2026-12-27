import array
import ast
import importlib
import json
from math import degrees, pi
from pathlib import Path
from struct import pack, unpack
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from carla_adapter import nonexpanding_slow_control
from carla_navfix import GPS, IMU, SPEED, PlanarNavFixProducer
from carla_wire import CAMERA_BYTES, CAMERA_NAMES, CAMERA_SHAPE, ControlReply, FrameStamp, matches_fixed_tick_grid


_PROJECT = Path(__file__).resolve().parents[2]
_AXLE = (-1.35, 0., -.2)
_PIXELS = memoryview(bytes((10, 22, 44, 255)) * (CAMERA_BYTES // 4)).cast('B', CAMERA_SHAPE)


class FixtureClock:
    frame = 0

    @classmethod
    def get_frame(cls):
        return cls.frame


class FixtureAgent:
    def __init__(self, host, port, debug=False):
        self.get_hero()

    def get_hero(self):
        raise AssertionError('The upstream actor lookup must not be used')


def _module(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


with patch.dict(sys.modules, {
    'carla': _module('carla', VehicleControl=SimpleNamespace),
    'leaderboard.autoagents.autonomous_agent': _module(
        'leaderboard.autoagents.autonomous_agent', AutonomousAgent=FixtureAgent,
        Track=SimpleNamespace(SENSORS='SENSORS')),
    'srunner.scenariomanager.timer': _module('srunner.scenariomanager.timer', GameTime=FixtureClock),
}):
    adapter = importlib.import_module('mv_bench2drive_agent')


def bundle(frame, seconds):
    result = {name: (frame, _PIXELS) for name in CAMERA_NAMES}
    lon = degrees(6. * seconds / 6_378_137.)
    result[GPS] = (frame, array.array('d', (0., lon, 0.)))
    result[IMU] = (frame, array.array('d', (0., 0., 0., 0., 0., 0., pi / 2.)))
    result[SPEED] = (frame, {'speed': 6.})
    return result


class Recorder:
    retired_reason = None

    def __init__(self):
        self.sent = []
        self.now = 10.
        self.delay = 0.
        self.wrong_digest = False
        self.allow_candidate = True

    def clock(self):
        return self.now

    def exchange(self, packet, *, deadline_s):
        self.sent.append((packet, deadline_s))
        self.now += self.delay
        if not self.allow_candidate:
            return ControlReply(packet.stamp,packet.sha256,'no_decision',(0.,0.,1.))
        return ControlReply(packet.stamp, '0' * 64 if self.wrong_digest else packet.sha256,
                            'candidate', (-.25, .4, 0.), allow_steering=True)

    def close(self):
        pass


class SensorControlTest(unittest.TestCase):
    def make_loop(self, *, allow_steering=True, observation_stride_ticks=1):
        supervisor = Recorder()
        nav = PlanarNavFixProducer(session='fixture', rear_axle_in_actor_ue_m=_AXLE, planar_verified=True)
        loop = adapter.SensorControlLoop(nav, supervisor, startup_budget_s=1., frame_budget_s=.1,
                                         allow_steering=allow_steering, clock=supervisor.clock,
                                         observation_stride_ticks=observation_stride_ticks)
        self.addCleanup(loop.close)
        return loop, supervisor

    def test_nav_warmup_then_same_frame_candidate_and_steady_deadline(self):
        loop, supervisor = self.make_loop()
        self.assertEqual(loop.step(bundle(1000, .05), 1000, .05), ('nav_warmup', (0., 0., 1.)))
        self.assertEqual(supervisor.sent, [])
        for frame, sec, deadline in ((1001, .10, 11.), (1002, .15, 10.1)):
            self.assertEqual(loop.step(bundle(frame, sec), frame, sec), ('candidate', (-.25, .4, 0.)))
            packet, opened_deadline = supervisor.sent[-1]
            self.assertEqual((packet.stamp.frame, packet.stamp.sim_us), (frame, round(sec * 1_000_000)))
            self.assertEqual(opened_deadline, deadline)
            self.assertAlmostEqual(packet.navigation.pose_xyz_rpy_ue[0], 6. * (sec - .05))
        self.assertNotEqual(supervisor.sent[0][0].sha256, supervisor.sent[1][0].sha256)

    def test_stale_mixed_missing_and_unexpected_frames_never_send_wire_request(self):
        for failure in ('stale', 'mixed-rgb', 'mixed-gnss', 'missing', 'extra', 'skip', 'bad-shape'):
            with self.subTest(failure=failure):
                loop, supervisor = self.make_loop()
                loop.step(bundle(20, .05), 20, .05)
                frame = {'stale': 20, 'skip': 22}.get(failure, 21)
                data = bundle(frame, .1)
                if failure == 'mixed-rgb':
                    data[CAMERA_NAMES[0]] = (20, _PIXELS)
                elif failure == 'mixed-gnss':
                    data[GPS] = (20, data[GPS][1])
                elif failure == 'missing':
                    del data[SPEED]
                elif failure == 'extra':
                    data['world_actor'] = (frame, object())
                elif failure == 'bad-shape':
                    data[CAMERA_NAMES[0]] = (frame, bytes(4))
                with self.assertRaises(ValueError):
                    loop.step(data, frame, .1)
                with self.assertRaisesRegex(RuntimeError, 'episode has ended'):
                    loop.step(bundle(21, .1), 21, .1)
                self.assertEqual(supervisor.sent, [])

    def test_late_or_foreign_reply_aborts_without_leaking_control(self):
        for failure in ('late', 'foreign', 'retired'):
            with self.subTest(failure=failure):
                loop, supervisor = self.make_loop()
                loop.step(bundle(10, .05), 10, .05)
                if failure == 'late':
                    supervisor.delay = 1.01
                elif failure == 'foreign':
                    supervisor.wrong_digest = True
                else:
                    supervisor.retired_reason = 'foreign_reply'
                with self.assertRaisesRegex(RuntimeError, 'Frame (control refused|transport retired)'):
                    loop.step(bundle(11, .1), 11, .1)
                with self.assertRaisesRegex(RuntimeError, 'episode has ended'):
                    loop.step(bundle(12, .15), 12, .15)

    def test_unsigned_steering_does_not_become_a_car_command(self):
        loop, _ = self.make_loop(allow_steering=False)
        loop.step(bundle(20, .05), 20, .05)
        self.assertEqual(loop.step(bundle(21, .1), 21, .1), ('controller_scope', (0., 0., 1.)))

    def test_sample_and_hold_has_an_exact_end_tick_and_cannot_extend_a_stopped_or_invalid_choice(self):
        loop, supervisor = self.make_loop(observation_stride_ticks=10)
        expected = 0
        for i in range(23):
            frame, seconds = 1000+i, (i+1)*.05
            data=bundle(frame,seconds)
            if i>=11:
                supervisor.allow_candidate=False
            status, control=loop.step(data,frame,seconds)
            if i in (1,11,21):
                expected+=1
                self.assertEqual(supervisor.sent[-1][0].stamp.frame,frame)
            self.assertEqual(len(supervisor.sent),expected)
            if i==0:
                self.assertEqual((status,control),('nav_warmup',(0.,0.,1.)))
            elif i==1:
                self.assertEqual((status,control),('candidate',(-.25,.4,0.)))
            elif 2<=i<=10:
                self.assertEqual((status,control),('held_candidate',(-.25,.4,0.)))
            else:
                self.assertEqual((status,control),('no_decision' if i in (11,21) else 'held_brake',(0.,0.,1.)))
        self.assertEqual([x[0].stamp.sim_us for x in supervisor.sent],[100_000,600_000,1_100_000])

    def test_no_sample_tick_still_validates_every_camera_and_navigation(self):
        for kind in ('bad_pixels','stale_frame','bad_nav'):
            with self.subTest(kind=kind):
                loop, supervisor = self.make_loop(observation_stride_ticks=10)
                loop.step(bundle(20,.05),20,.05)
                loop.step(bundle(21,.10),21,.10)
                items=bundle(22,.15)
                if kind=='bad_pixels':
                    items[CAMERA_NAMES[0]]=(22,bytes(4))
                elif kind=='stale_frame':
                    items[CAMERA_NAMES[0]]=(21,_PIXELS)
                else:
                    items[SPEED]=(22,{'speed':float('nan')})
                with self.assertRaises((ValueError,RuntimeError)):
                    loop.step(items,22,.15)
                self.assertEqual(len(supervisor.sent),1)
                with self.assertRaisesRegex(RuntimeError,'episode has ended'):
                    loop.step(bundle(23,.20),23,.20)

    def test_rollback_replaces_latched_command_with_braking_and_is_not_sent(self):
        loop, supervisor = self.make_loop(observation_stride_ticks=10)
        loop.navigation = PlanarNavFixProducer(session='rollback-fixture', rear_axle_in_actor_ue_m=_AXLE,
                                               planar_verified=True, protect_rollback=True)
        for i, t in ((20,.05),(21,.10)):
            data = bundle(i,t)
            data[SPEED] = (i,{'speed':3.58})
            loop_status = loop.step(data,i,t)[0]
        self.assertEqual(loop_status,'candidate')
        bad = bundle(22,.15)
        bad[SPEED] = (22,{'speed':-.474})
        self.assertEqual(loop.step(bad,22,.15),('rollback_protective',(0.,0.,1.)))
        self.assertEqual(len(supervisor.sent),1)
        renewed = bundle(23,.20)
        renewed[SPEED] = (23,{'speed':0.})
        self.assertEqual(loop.step(renewed,23,.20),('motion_protective',(0.,0.,1.)))
        self.assertEqual(len(supervisor.sent),1)
        stable = bundle(24,.25)
        stable[SPEED] = (24,{'speed':0.})
        self.assertEqual(loop.step(stable,24,.25)[0],'candidate')
        self.assertEqual(len(supervisor.sent),2)

    def test_rejected_navigation_trace_keeps_inputs_without_sending_a_command(self):
        loop, supervisor = self.make_loop()
        from io import StringIO

        trace = StringIO()
        loop._trace_file = trace
        loop.step(bundle(20,.05),20,.05)
        bad = bundle(21,.10)
        bad[SPEED] = (21, {'speed':-.02})
        with self.assertRaisesRegex(RuntimeError,'invalid_sensor'):
            loop.step(bad,21,.10)
        row = json.loads(trace.getvalue().splitlines()[-1])
        self.assertEqual(row['navigation_reason'],'invalid_sensor')
        self.assertEqual(row['navigation_inputs']['signed_speed_mps'],-.02)
        self.assertEqual(row['command']['kind'],'none')
        self.assertEqual(supervisor.sent, [])

    def test_bad_reply_on_next_sample_does_not_extend_prior_actuation(self):
        loop, supervisor = self.make_loop(observation_stride_ticks=10)
        for i in range(11):
            frame, seconds = 100+i, (i+1)*.05
            loop.step(bundle(frame,seconds),frame,seconds)
        supervisor.wrong_digest = True
        with self.assertRaisesRegex(RuntimeError,'Frame control refused: stale_frame'):
            loop.step(bundle(111,.60),111,.60)
        self.assertEqual(len(supervisor.sent),2)
        with self.assertRaisesRegex(RuntimeError,'episode has ended'):
            loop.step(bundle(112,.65),112,.65)

    def test_effort_comparison_is_same_frame_and_not_a_candidate_name_heuristic(self):
        stamp=FrameStamp('exposure',7,350_000)
        def candidate(throttle,brake,*,digest='1'*64,steer=0.):
            return ControlReply(stamp,digest,'candidate',(steer,throttle,brake),allow_steering=True)

        moving=candidate(.1,0.)
        braking=candidate(0.,.4)
        assert nonexpanding_slow_control(candidate(.05,0.),moving)
        assert nonexpanding_slow_control(candidate(0.,.5),braking)
        assert not nonexpanding_slow_control(candidate(.2,0.),moving)
        assert not nonexpanding_slow_control(candidate(0.,.3),braking)  # releasing brake also increases effort
        assert not nonexpanding_slow_control(candidate(0.,.5,digest='2'*64),braking)
        assert not nonexpanding_slow_control(candidate(0.,.5,steer=.1),braking)
        assert not nonexpanding_slow_control(candidate(0.,1.),ControlReply(stamp,'1'*64,'no_decision',(0.,0.,1.)))

    def test_native_launch_uses_only_one_declared_bootstrap_and_no_factory_override(self):
        with TemporaryDirectory() as work:
            root=Path(work)
            launcher, manifest, config=(root/n for n in ('native','manifest.json','config.json'))
            launcher.write_text('#!/bin/sh\nexit 0\n')
            launcher.chmod(0o700)
            manifest.write_text('{}')
            data=dict(project_root=str(_PROJECT),worker_launch={'launcher':str(launcher),'manifest':str(manifest)},
                      rear_axle_in_actor_ue_m=list(_AXLE),planar_verified=True,pinhole_verified=True,
                      startup_budget_s=10.,frame_budget_s=1.,slow_budget_s=2.,steering_calibration=None,
                      observation_stride_ticks=10,synchronous_wait_verified=True,slow_mode='forward-zone')
            config.write_text(json.dumps(data))
            with patch.object(adapter,'FrameSupervisor') as create:
                loop=adapter._load_loop(str(config),'native-config')
                argv=create.call_args[0][0]
                env=create.call_args[1]['env']
            self.addCleanup(loop.close)
            self.assertEqual(argv[:4],[str(launcher),'--worker','--manifest',str(manifest)])
            self.assertNotIn('--factory',argv)
            self.assertEqual(set(env),{'PATH','LC_ALL','PYTHONDONTWRITEBYTECODE'})
            self.assertEqual(argv[argv.index('--slow-mode')+1],'forward-zone')
            for changed in ({'factory':'a:b'},{'synchronous_wait_verified':False},{'observation_stride_ticks':2}):
                config.write_text(json.dumps(dict(data,**changed)))
                with self.assertRaises(ValueError):
                    adapter._load_loop(str(config),'native-config')

    def test_launch_propagates_only_prespecified_study_thresholds(self):
        import os
        with TemporaryDirectory() as work:
            root = Path(work)
            launcher, manifest, config = (root/name for name in ('native','manifest.json','config.json'))
            launcher.write_text('#!/bin/sh\nexit 0\n')
            launcher.chmod(0o700)
            manifest.write_text('{}')
            data = dict(project_root=str(_PROJECT), worker_launch={'launcher':str(launcher),'manifest':str(manifest)},
                        rear_axle_in_actor_ue_m=list(_AXLE), planar_verified=True, pinhole_verified=True,
                        startup_budget_s=30., frame_budget_s=30., slow_budget_s=26., study_mode='D',
                        synchronous_wait_verified=True, same_frame_wait_s=24.,
                        steering_calibration=[2.86,.6,0.,5.], steering_max_command=.6,
                        longitudinal_calibration=dict(speed_mps=[0.,5.], coast_throttle=[0.,.45], launch_throttle=.6,
                            max_throttle=.65, max_brake=.18, speed_gain=.45, deadband_mps=.05))
            for threshold in (.25, .35):
                folder = root/str(threshold)
                folder.mkdir()
                config.write_text(json.dumps(dict(data, occlusion_threshold=threshold)))
                env = {'MV_STUDY_EPISODE_SEED':'0', 'MV_STUDY_TRACE':str(folder/'trace.jsonl')}
                with patch.dict(os.environ, env), patch.object(adapter,'FrameSupervisor') as create, \
                        patch.object(adapter,'GpsRoutePlan'):
                    loop = adapter._load_loop(str(config),'threshold')
                    loop.close()
                    argv = create.call_args[0][0]
                    self.assertEqual(argv[argv.index('--study-threshold')+1], str(threshold))
            for wait in (0., 25.):
                config.write_text(json.dumps(dict(data, same_frame_wait_s=wait)))
                with self.assertRaisesRegex(ValueError, 'Waiting for current Slow'):
                    adapter._load_loop(str(config),'threshold')
            for change in ({'occlusion_threshold':.26}, {'occlusion_threshold':.25,'study_mode':None}):
                config.write_text(json.dumps(dict(data, **change)))
                with self.assertRaisesRegex(ValueError, 'study threshold'):
                    adapter._load_loop(str(config),'threshold')

    def test_float32_game_clock_drift_is_accepted_but_a_missing_tick_is_not(self):
        delta = unpack('f',pack('f',.05))[0]
        first = FrameStamp('long-route',100,123_456)
        for ticks in (1, 2000, 4000, 30_000):
            elapsed_us = round(ticks * delta * 1_000_000.)
            current = FrameStamp(first.session,first.frame+ticks,first.sim_us+elapsed_us)
            self.assertTrue(matches_fixed_tick_grid(first,current))
            missing = FrameStamp(current.session,current.frame+1,current.sim_us)
            self.assertFalse(matches_fixed_tick_grid(first,missing))
        self.assertFalse(matches_fixed_tick_grid(first,FrameStamp('foreign',101,173_456)))

    def test_random_late_wait_is_not_silently_enabled(self):
        data = dict(project_root=str(_PROJECT), worker_python=sys.executable,
                    factory='carla_worker_fixture:visible_veto_fixture', rear_axle_in_actor_ue_m=list(_AXLE),
                    planar_verified=True, pinhole_verified=True, startup_budget_s=10., frame_budget_s=2.,
                    slow_budget_s=.3, steering_calibration=None, same_frame_wait_s=.2)
        with TemporaryDirectory() as work:
            path = Path(work) / 'config.json'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'verified synchronous'):
                adapter._load_loop(str(path),'untouched')

    def test_local_rear_optics_cannot_be_passed_to_the_official_adapter(self):
        data = dict(project_root=str(_PROJECT), worker_python=sys.executable,
                    factory='carla_worker_fixture:visible_veto_fixture', rear_axle_in_actor_ue_m=list(_AXLE),
                    planar_verified=True, pinhole_verified=True, startup_budget_s=10., frame_budget_s=2.,
                    slow_budget_s=.3, steering_calibration=None, camera_profile='rear_overlap_lab')
        with TemporaryDirectory() as work:
            path = Path(work) / 'config.json'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'not qualified for the official evaluator'):
                adapter._load_loop(str(path),'untouched')

    def test_native_agent_portion_accepts_pinned_python_37_grammar(self):
        script = Path(__file__).with_name('mv_bench2drive_agent.py')
        ast.parse(script.read_text(),feature_version=(3,7))

    def test_agent_to_worker_default_fast_and_verified_current_slow(self):
        for wait, mode in ((False,'timed'),(True,'timed'),(False,'forward-zone')):
            with self.subTest(wait=wait, mode=mode):
                self._run_agent(wait, mode)

    def test_effort_guard_still_accepts_a_verified_increase_in_braking(self):
        self._run_agent(True,'timed',guard=True)

    def _run_agent(self, wait, mode, guard=False):
        config = dict(project_root=str(_PROJECT), worker_python=sys.executable,
                      factory='carla_worker_fixture:visible_veto_fixture',
                      rear_axle_in_actor_ue_m=list(_AXLE), planar_verified=True, pinhole_verified=True,
                      startup_budget_s=10., frame_budget_s=2., slow_budget_s=.3,
                      steering_calibration=None)
        if wait:
            config.update(same_frame_wait_s=.2, synchronous_wait_verified=True)
        if mode=='forward-zone':
            config.update(slow_mode=mode, frame_budget_s=1.)
        if guard:
            config.update(observation_stride_ticks=10,limit_slow_forward_effort=True)
        with TemporaryDirectory() as work:
            path = Path(work) / 'config.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            agent = getattr(adapter, adapter.get_entry_point())('localhost', 2000, False)
            self.addCleanup(agent.destroy)
            agent.set_global_plan([object()], [object()])
            agent.setup(str(path) + '+RouteScenario_3255_rep0_Town13')
            sensors = agent.sensors()
            self.assertEqual(agent.track, 'SENSORS')
            self.assertEqual([x['id'] for x in sensors], list(CAMERA_NAMES) + [GPS, IMU, SPEED])
            self.assertEqual([x['type'] for x in sensors],
                             ['sensor.camera.rgb'] * 6 + ['sensor.other.gnss', 'sensor.other.imu', 'sensor.speedometer'])
            for idx in range(12):
                frame, seconds = 1000 + idx, (idx + 1) * .05
                FixtureClock.frame = frame
                control = agent.run_step(bundle(frame, seconds), seconds)
                self.assertEqual((control.steer, control.throttle, control.brake), (0., 0., 1. if idx < 11 else .25 if wait else 0.))
            expected={'nav_warmup':1,'no_decision':1,'held_brake':9,'candidate':1} if guard else {
                'nav_warmup':1,'no_decision':10,'candidate':1}
            self.assertEqual(dict(agent._counts),expected)
            agent.destroy()


if __name__ == '__main__':
    unittest.main()
