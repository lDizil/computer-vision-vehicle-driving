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

    def clock(self):
        return self.now

    def exchange(self, packet, *, deadline_s):
        self.sent.append((packet, deadline_s))
        self.now += self.delay
        return ControlReply(packet.stamp, '0' * 64 if self.wrong_digest else packet.sha256,
                            'candidate', (-.25, .4, 0.), allow_steering=True)

    def close(self):
        pass


class SensorControlTest(unittest.TestCase):
    def make_loop(self, *, allow_steering=True):
        supervisor = Recorder()
        nav = PlanarNavFixProducer(session='fixture', rear_axle_in_actor_ue_m=_AXLE, planar_verified=True)
        loop = adapter.SensorControlLoop(nav, supervisor, startup_budget_s=1., frame_budget_s=.1,
                                         allow_steering=allow_steering, clock=supervisor.clock)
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

    def _run_agent(self, wait, mode):
        config = dict(project_root=str(_PROJECT), worker_python=sys.executable,
                      factory='carla_worker_fixture:visible_veto_fixture',
                      rear_axle_in_actor_ue_m=list(_AXLE), planar_verified=True, pinhole_verified=True,
                      startup_budget_s=10., frame_budget_s=2., slow_budget_s=.3,
                      steering_calibration=None)
        if wait:
            config.update(same_frame_wait_s=.2, synchronous_wait_verified=True)
        if mode=='forward-zone':
            config.update(slow_mode=mode, frame_budget_s=1.)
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
            self.assertEqual(dict(agent._counts), {'nav_warmup': 1, 'no_decision': 10, 'candidate': 1})
            agent.destroy()


if __name__ == '__main__':
    unittest.main()
