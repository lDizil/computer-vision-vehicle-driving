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
        rows = [r for r in forecast.diagnostics if r.candidate_id in ('maintain', 'brake')]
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
                assert trace['corridor_cells'] == trace['occluded_cells'] > 0
            if mode == 'D':
                assert trace['safety_veto'] == 'no_grounded_switch'
            if mode == 'C':
                assert 'safety_veto' not in trace
    assert len(fingerprints) == 1
    assert chosen == {'A':'maintain','B':'brake','C':'brake','D':'maintain'}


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
