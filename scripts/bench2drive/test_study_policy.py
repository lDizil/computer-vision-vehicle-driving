from dataclasses import replace
from io import BytesIO, StringIO
from types import SimpleNamespace

import numpy as np
import pytest

from carla_route_plan import GpsRoutePlan
from carla_wire import FrameStamp, NavFix, RawObservation, RouteIntent, read_observation, write_observation
from hybrid_drive.experiments.object_time_hybrid import ObjectTimeAdvice
from hybrid_drive.fast.forecast_proposals import ForecastObject, propose_from_forecast
from hybrid_drive.fast.pairwise_road_rank import rank_paired_road_candidates
from hybrid_drive.fast.scene_fast_runtime import FastSceneResult
from hybrid_drive.fast.scene_payload import FastScene, RoadEvidence, SceneGrid
from hybrid_drive.safety.timed_contact import measure_timed_contacts
from hybrid_drive.safety.timed_veto import ground_timed_alternatives
from study import policy
from test_carla_live_worker import open_worker, packet
import test_mv_bench2drive_agent as agent_fixture
from carla_worker_fixture import ScriptedHybrid


class StudyFixture(ScriptedHybrid):
    def __init__(self):
        super().__init__()
        self.slow_calls = 0

    def prepare_fast(self, previous, current):
        ready = super().prepare_fast(previous, current)
        grid = SceneGrid(-5., -20., .5, 120, 80)
        p = np.ones((grid.rows, grid.cols))
        road = RoadEvidence(grid, p, p * 0, np.zeros_like(p, dtype=bool))
        forecast = replace(propose_from_forecast(current.snapshot_id, current.ref_time_us,
                                                 ready.plan.reference_pose, 6., []),
                           plan=ready.plan)
        # The scripted brake uses -1.5 m/s², not the native profile's -3 m/s².
        times = np.arange(21)*.125
        rows = [replace(r,dense_poses=tuple((6*t-.75*t*t,0.,0.) for t in times)) if r.candidate_id=='brake' else r
                for r in forecast.diagnostics if r.candidate_id in ('maintain', 'brake')]
        if len(rows) != 2:
            raise AssertionError('Expected two diagnostic paths from the fixture')
        actor = ForecastObject('fast', (17., 0., 1.), (1., 1., 2.), 0., (0., 0.), .95)
        scene = FastScene(current.snapshot_id, current.content_sha256, current.ref_time_us,
                          (actor,), ready.plan, road)
        rank = rank_paired_road_candidates(ready.plan.candidates, {'maintain': False, 'brake': True},
                                           road.drivable, road.known, grid,
                                           offroad_threshold=.5, onroad_threshold=.7)
        return replace(ready, forecast=FastSceneResult(scene, replace(forecast, diagnostics=tuple(rows)), rank, road, .7))

    def advise(self, ready, take, request):
        self.slow_calls += 1
        before, now = take()
        assert (now.snapshot_id, before.snapshot_id) == (ready.current.snapshot_id, ready.previous.snapshot_id)
        shared = measure_timed_contacts(ready.plan, ready.forecast.scene.boxes)
        independent = measure_timed_contacts(ready.plan, ())
        observation = SimpleNamespace(ground=lambda req, ids, order:
                                      ground_timed_alternatives(req, ids, order, shared, independent, frozenset(), frozenset()))
        return ObjectTimeAdvice(request, ('maintain', 'brake'), 'brake', observation)


def test_modes_change_only_the_documented_layer_on_one_observation():
    chosen, fingerprints = {}, set()
    for mode in 'ABCD':
        fixture = StudyFixture()
        with open_worker(fixture, study_mode=mode, same_frame_wait_s=.2, paused_simulator=True) as worker:
            worker.handle(packet())
            reply = worker.handle(packet(11))
            trace = worker.last_frame_trace
            assert reply.source_sha256 == trace['source_sha256']
            fingerprints.add((trace['fast_candidates_sha256'], trace['fast_choice_id']))
            chosen[mode] = trace['selected_id']
            assert fixture.slow_calls == int(mode in 'CD')
            if mode in 'CD':
                assert trace['slow_proposed_id'] == 'brake'
                assert trace['trigger_visibility'] and not trace['trigger_contact']
                assert trace['corridor_cells'] == trace['occluded_cells'] > 0
            if mode == 'D':
                assert trace['safety_veto'] == 'no_grounded_switch'
                item, = trace['veto_alternatives']
                assert (item['candidate_id'], item['verdict']) == ('brake', 'independent_support_missing')
                pair, = item['comparisons']
                assert pair['skipped_candidate'] == 'maintain'
                assert pair['independent']['removed'] is None
            if mode == 'C':
                assert 'safety_veto' not in trace and 'veto_alternatives' not in trace
    assert len(fingerprints) == 1
    assert chosen == {'A':'maintain','B':'brake','C':'brake','D':'maintain'}


def test_study_evaluator_requires_new_history_after_sensor_rollback():
    with open_worker(StudyFixture(), study_mode='A', clear_history_on_gap=True) as worker:
        for i in range(1,12):
            reply = worker.handle(packet(i))
        assert reply.status=='candidate'
        # Tick 12 remained protective on the evaluator side, not a model observation.
        for i in range(13,23):
            assert worker.handle(packet(i)).status=='no_decision'
        assert worker.handle(packet(23)).status=='candidate'


def test_slow_timeout_never_authorizes_later_capture(monkeypatch):
    model = StudyFixture()
    original = model.advise
    from time import sleep
    from threading import Event

    finished = Event()

    def delayed(*args):
        sleep(.1)
        result = original(*args)
        finished.set()
        return result

    monkeypatch.setattr(model, 'advise', delayed)
    with open_worker(model, study_mode='C', same_frame_wait_s=.005, paused_simulator=True) as worker:
        worker.handle(packet())
        worker.handle(packet(2))
        assert worker.handle(packet(11)).control == (0., 0., 0.)
        assert worker.last_frame_trace['worker_status'] == 'slow_wait_expired'
        assert finished.wait(2.)
        assert worker.handle(packet(12)).control == (0., 0., 0.)


@pytest.mark.parametrize("intent", (RouteIntent(8, 2, 16), RouteIntent(8., 2., 16.)))
def test_frame_route_intent_is_fingerprinted_and_roundtrips(intent):
    source = packet(11)
    assert source.sha256 != replace(source, route_intent=intent).sha256
    target = replace(source, route_intent=intent)
    buf = BytesIO()
    write_observation(buf, target)
    buf.seek(0)
    restored = read_observation(buf)
    assert isinstance(restored, RawObservation)
    assert (restored.route_intent, restored.sha256) == (target.route_intent, target.sha256)


def test_route_matching_uses_local_pose_and_goal_instead_of_privileged_actors():
    def plan(points):
        return GpsRoutePlan([({'lat': y, 'lon': x, 'z': 0.}, None) for x, y in points])

    def fix(x, y, heading):
        return NavFix(FrameStamp('fixture', 5, 50_000), (x,y,0,0,0,heading), (6,0,0,0))

    straight = plan([(0.,0.), (5.,0.), (10.,0.), (15.,0.)])
    ahead = straight.preview(fix(4.,0.,0.), lambda gps:(gps[1], gps[0], gps[2]))
    assert (ahead.forward_m, ahead.left_m, ahead.remaining_m) == pytest.approx((7.8, 0., 11.))
    left = plan([(0.,0.), (6.,0.), (8.,-3.), (8.,-10.)])
    turned = left.preview(fix(4.,0.,0.), lambda gps:(gps[1], gps[0], gps[2]))
    assert turned.left_m > 3. and turned.forward_m == 4.
    route = plan([(0.,0.), (8.,0.), (8.,8.), (0.,8.), (0.,0.), (-6.,0.)])
    assert route.preview(fix(0.,0.,0.),lambda gps:(gps[1],gps[0],gps[2])).remaining_m == 38.
    near_goal = left.preview(fix(8.,-9.5,-90.), lambda gps:(gps[1], gps[0], gps[2]))
    assert near_goal.forward_m == pytest.approx(.5) and near_goal.remaining_m == pytest.approx(.5)


def test_observation_fingerprint_is_not_the_per_session_wire_identity():
    import json
    test = agent_fixture.SensorControlTest()
    try:
        first, _ = test.make_loop()
        second, _ = test.make_loop()
        first._trace_file, second._trace_file = StringIO(), StringIO()
        for initial, loop in ((1000, first), (2000, second)):
            loop.step(agent_fixture.bundle(initial, .05), initial, .05)
            loop.step(agent_fixture.bundle(initial + 1, .10), initial + 1, .10)
        source, target = (json.loads(loop._trace_file.getvalue().splitlines()[-1]) for loop in (first, second))
        assert source['wire_sha256'] != target['wire_sha256']
        assert source['observation_sha256'] == target['observation_sha256']
        assert source['sensor_count'] == 9 and source['command']['applied_ns'] is None
    finally:
        test.doCleanups()


def _corridor(poses, speed, known, grid=None):
    from hybrid_drive.contracts.trajectory import Trajectory
    from hybrid_drive.fast.metric_bev import BevGrid

    grid = grid or BevGrid()
    x, y = grid.xy()
    mask = np.broadcast_to(known(x, y), x.shape)
    road = RoadEvidence(grid, np.zeros_like(x), np.zeros_like(x), mask)
    return policy._unobserved_corridor(Trajectory(poses, .5), speed, road)


def test_native_corridor_counts_each_side_once_and_excludes_initial_footprint():
    poses = [(2., 0., 0.), (4., 0., 0.)]
    # New strip is x=(3.5, 7.5]: three rows, two columns with centers outside the car.
    assert _corridor(poses, 6., lambda x, y: y < 0) == (3, 6)
    assert _corridor(poses, 6., lambda x, y: (x >= 3.) & (abs(y) == 1.)) == (0, 6)
    assert _corridor(poses, 6., lambda x, y: False) == (6, 6)
    assert _corridor(poses, 0., lambda x, y: False) == (0, 0)


def test_short_motion_inside_one_row_and_touching_boundary():
    for length in (.01, .5):
        assert _corridor([(length, 0., 0.)], 4., lambda x, y: False) == (2, 2)
    assert _corridor([(.501, 0., 0.)], 4., lambda x, y: False) == (4, 4)
    assert _corridor([(8., 0., 0.)], 1., lambda x, y: False) == (2, 2)


def test_long_plans_stop_at_horizon_and_motion_can_end_before_a_turn():
    long = [(.5*i, 0., 0.) for i in range(1, 7)]
    assert _corridor(long, 6., lambda x, y: False) == (4, 4)
    turn = [(.5, 0., 0.), (.6, 0., .2)]
    assert _corridor(turn, 1., lambda x, y: False) == (2, 2)


def test_rotated_corridor_preserves_symmetry_and_outside_unknown():
    poses = [(1., .1, .2), (2., .45, .45)]
    mirrored = [(x, -y, -a) for x, y, a in poses]
    left = _corridor(poses, 6., lambda x, y: y <= 0)
    assert left == _corridor(mirrored, 6., lambda x, y: y >= 0)
    assert 0 < left[0] < left[1]
    clipped = SceneGrid(4., -2., 2., 1, 2)
    assert _corridor([(4., 0., 0.)], 6., lambda x, y: True, clipped) == (4, 6)


def test_trigger_strict_threshold_and_contact_do_not_require_visibility():
    assert not policy.TriggerEvidence(None, 7, 20).triggered
    assert policy.TriggerEvidence(None, 8, 20).triggered
    assert policy.TriggerEvidence(0., 0, 0).triggered
    assert not policy.TriggerEvidence(None, 0, 0).triggered


def test_corridor_has_no_credit_for_cells_outside_current_known_mask():
    from hybrid_drive.contracts.trajectory import Trajectory
    trajectory = Trajectory([(3*i, 0., 0.) for i in range(1,6)], .5)
    grid = SceneGrid(-3., -.99, .5, 18, 4)
    road = RoadEvidence(grid, np.zeros((18,4)), np.zeros((18,4)), np.ones((18,4),dtype=bool))
    unknown, total = policy._unobserved_corridor(trajectory, 10., road)
    assert 0 < unknown < total


def test_turn_can_start_from_rest_only_with_explicit_zero_speed_controller_calibration():
    from hybrid_drive.contracts.motion import EgoMotion
    from hybrid_drive.experiments.curved_fast import TurnObservation, curved_candidate
    from hybrid_drive.contracts.trajectory import Pose2D
    from carla_steering import SimulatorSteeringProfile, request_steering

    motion = EgoMotion(0.,0.,0.,0.)
    plan = propose_from_forecast('fixture',500_000,Pose2D(0.,0.,0.),
                                0., (),initial_acceleration_mps2=0.).plan
    straight = next(c for c in plan.candidates if c.candidate_id == 'accelerate')
    left = curved_candidate(straight,TurnObservation(.12,0.,0.,0.))
    zero = SimulatorSteeringProfile(2.9,.55,0.,10.)
    moving = SimulatorSteeringProfile(2.9,.55,.3,10.)
    assert request_steering(left.trajectory,motion,zero) is None
    assert request_steering(left.trajectory,motion,moving,allow_calibrated_zero_speed=True) is None
    assert request_steering(left.trajectory,motion,zero,allow_calibrated_zero_speed=True).ue_steer < 0.


def test_approaching_curvature_lowers_speed_before_steering_target_bends():
    from math import cos, sin

    path = [(float(x),0.) for x in range(13)]
    path += [(12. + 5. * sin(i*.2), -5. * (1.-cos(i*.2))) for i in range(1,9)]
    path += [(17.,float(y)) for y in range(-6,-19,-1)]
    plan = GpsRoutePlan([({'lat':y,'lon':x,'z':0.},None) for x,y in path])
    fix=NavFix(FrameStamp('fixture',0,0),(7.,0.,0.,0.,0.,0.),(1.,0.,0.,0.))
    intent=plan.preview(fix,lambda gps:(gps[1],gps[0],gps[2]))
    assert intent.left_m == 0.
    assert 0. < intent.approach_speed_mps < 6.


@pytest.mark.parametrize('mode', ['C', 'D'])
def test_smart_trigger_keeps_fast_live_and_uses_simulation_time(mode):
    model = StudyFixture()
    with open_worker(model, study_mode=mode, same_frame_wait_s=.2, paused_simulator=True) as worker:
        for i in range(1, 7):
            worker.handle(packet(i))
        for i in range(11, 17):
            reply = worker.handle(packet(i))
            trace = worker.last_frame_trace
            assert reply.status == 'candidate'
            assert trace['visibility_repeat_us'] == 250_000
            if i in (11, 16):
                assert trace['trigger'] == 'launched'
                if mode == 'C':
                    assert reply.control[2] > 0 and reply.lease.fallback_control == (0., 0., 0.)
                else:
                    assert trace['safety_veto'] == 'no_grounded_switch'
                    assert reply.control == (0., 0., 0.)
                continue
            assert trace['trigger'] == 'visibility_cooldown'
            assert trace['visibility_remaining_us'] == (16 - i) * 50_000
            assert 'slow_request_id' not in trace and reply.lease is None
            assert reply.control == (0., 0., 0.)
            assert trace['selected_id'] == trace['fast_choice_id']
    assert model.slow_calls == 2


def test_smart_trigger_contacts_and_new_risks_bypass_cooldown():
    gate = policy.Schedule()
    visible = policy.TriggerEvidence(None, 1, 2)
    contact = policy.TriggerEvidence(0., 1, 2)
    low = policy.TriggerEvidence(None, 7, 20)
    only_contact = policy.TriggerEvidence(2.5, 0, 0)
    def step(frame, evidence, *, submit=True, drift=0):
        stamp = FrameStamp('t', frame, frame * 50_000 + drift)
        nonlocal gate
        gate, check = gate.observe(stamp, evidence, None)
        wait = 0 if check.reason else check.remaining_us
        if not wait and evidence.triggered and submit:
            gate = gate.submitted(check)
        return wait
    assert step(1, visible) == 0
    assert step(2, visible) == 200_000
    assert step(3, contact) == 0
    assert step(4, contact) == 0
    assert step(5, visible) == 200_000
    step(6, low)
    assert step(7, visible) == 0
    assert step(8, only_contact) == 0
    assert step(9, visible) == 0
    assert step(11, visible) == 0  # gap
    assert step(12, visible) == 200_000
    assert step(13, visible) == 150_000
    assert step(14, visible) == 100_000
    assert step(15, visible) == 50_000
    assert step(16, visible, drift=-1) == 1
    assert step(17, visible, submit=False) == 0
    assert step(18, visible) == 0  # a denied submission did not start a timer
    assert gate.observe(FrameStamp('new', 19, 950_000), visible, None)[1].reason == 'visibility'


def test_smart_trigger_contact_is_immediate_even_during_visibility_cooldown(monkeypatch):
    evidence = iter((policy.TriggerEvidence(None, 1, 2), policy.TriggerEvidence(0., 1, 2),
                     policy.TriggerEvidence(None, 1, 2), policy.TriggerEvidence(None, 0, 3),
                     policy.TriggerEvidence(None, 1, 2)))
    monkeypatch.setattr(policy, 'trigger_evidence', lambda *_: next(evidence))
    model = StudyFixture()
    with open_worker(model, study_mode='D', same_frame_wait_s=.2, paused_simulator=True) as w:
        for i in range(1, 6):
            w.handle(packet(i))
        for frame, expected in enumerate(('launched','launched','visibility_cooldown','not_triggered','launched'), 11):
            w.handle(packet(frame))
            assert w.last_frame_trace['trigger'] == expected
    assert model.slow_calls == 3
