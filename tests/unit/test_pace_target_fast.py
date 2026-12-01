from dataclasses import replace
from math import cos, sin
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.contracts.trajectory import Pose2D
from hybrid_drive.experiments.occlusion_action import first_step_stop_distance, held_step_clear
from hybrid_drive.experiments.pace_target_fast import PaceTargetFast
from hybrid_drive.fast.forecast_proposals import ForecastObject, propose_from_forecast
from hybrid_drive.fast.pairwise_road_rank import rank_paired_road_candidates
from hybrid_drive.fast.scene_fast_runtime import FastSceneResult
from hybrid_drive.fast.scene_payload import FastScene, RoadEvidence, SceneGrid
from hybrid_drive.geometry.camera import CameraCalibration


def _snapshot(name, time_us, x, motion, *, yaw=0., pitch=0., z=0.):
    raw = np.zeros((4, 6, 3), np.uint8)
    intrinsic = ((4., 0., 2.5), (0., 4., 1.5), (0., 0., 1.))
    optical = ((0., -1., 0., 0.), (0., 0., -1., 1.5), (1., 0., 0., 0.), (0., 0., 0., 1.))
    views = tuple(SurroundView(direction, CameraCalibration(direction.value, 6, 4, intrinsic, optical), raw)
                  for direction in SURROUND_ORDER)
    transform = ((cos(yaw)*cos(pitch), -sin(yaw), cos(yaw)*sin(pitch), x),
                 (sin(yaw)*cos(pitch), cos(yaw), sin(yaw)*sin(pitch), 0.),
                 (-sin(pitch), 0., cos(pitch), z), (0., 0., 0., 1.))
    return CameraSnapshot(name, time_us, transform, motion, views, rig_id='pace-geometry')


def _fixture(*, speed=2., initial_ax=0., actors=(), unknown=(), missing_fresh=(), refine=False, grid_step=.25):
    measured = EgoMotion(speed, 0., initial_ax, 0.)
    current = _snapshot('now', 1_000_000, 0., measured)
    previous = _snapshot('past', 500_000, -max(speed, .1)/2, measured)
    grid = SceneGrid(-4., -7., grid_step, 128, 56)
    shape = (grid.rows, grid.cols)
    drivable, divider = np.full(shape, .93), np.zeros(shape)
    combined = np.ones(shape, bool)
    for cell in unknown:
        combined[grid.index(*cell)] = False
    fresh = combined.copy()
    for cell in missing_fresh:
        fresh[grid.index(*cell)] = False
    all_visible = RoadEvidence(grid, drivable, divider, combined)
    current_only = RoadEvidence(grid, drivable, divider, fresh)
    base = propose_from_forecast(current.snapshot_id, current.ref_time_us, Pose2D(0., 0., 0.), speed, actors,
                                 initial_acceleration_mps2=initial_ax, refine_braking=refine)
    rank = rank_paired_road_candidates(
        base.plan.candidates, {d.candidate_id: d.first_overlap_s is None for d in base.diagnostics},
        all_visible.drivable, all_visible.known, grid, offroad_threshold=.55, onroad_threshold=.75,
    )
    scene = FastScene(current.snapshot_id, current.content_sha256, current.ref_time_us, actors, base.plan, all_visible)
    return FastSceneResult(scene, base, rank, current_only, .75), current, previous


def _prefer(fixture, target=5.):
    original, now, earlier = fixture
    wrapper = PaceTargetFast(lambda _now, _earlier: original, target)
    return wrapper(SimpleNamespace(snapshot=now), SimpleNamespace(snapshot=earlier))


def _candidate(result, key):
    return next(candidate for candidate in result.scene.plan.candidates if candidate.candidate_id == key)


def test_fully_supported_moving_recovery_changes_only_existing_priority():
    fixture = _fixture()
    original = fixture[0]
    assert original.paired_road.ordered[0] == 'maintain'
    improved = _prefer(fixture)
    assert improved.paired_road.ordered == ('accelerate', *(key for key in original.paired_road.ordered if key != 'accelerate'))
    assert improved.scene is original.scene and improved.current_road is original.current_road
    assert improved.base is original.base
    assert improved.paired_road.assessments is original.paired_road.assessments
    assert improved.paired_road.comparisons is original.paired_road.comparisons


@pytest.mark.parametrize('speed', [0., .29, 5., 5.2])
def test_pace_does_not_restart_or_promote_an_already_full_pace(speed):
    fixture = _fixture(speed=speed)
    assert _prefer(fixture) is fixture[0]


def test_setpoint_is_checked_at_end_of_physical_hold_not_mean_step_speed():
    speed = 4.9
    original, now, earlier = _fixture(speed=speed)
    # The mean speed of accelerate still looks allowable, but its final speed does not.
    x_first = _candidate(original, 'accelerate').trajectory.poses[0, 0]
    assert 2.*x_first < 5. < 4.*x_first - speed
    improved = _prefer((original, now, earlier))
    assert improved.paired_road.ordered[0] == 'ease_forward'

    fixture = _fixture(speed=4.9, initial_ax=.3)
    assert _prefer(fixture, target=4.95) is fixture[0]  # baseline step alone reaches the target


def test_shared_initial_unknown_can_remain_unknown_but_new_support_is_mandatory():
    initial = ((-1., 0.),)
    fixture = _fixture(unknown=initial)
    baseline = fixture[0].paired_road
    assert baseline.initial_unknown and not baseline.initial_offroad
    improved = _prefer(fixture)
    assert improved.paired_road.ordered[0] == 'accelerate' and improved.paired_road.initial_unknown
    assert baseline.assessments['maintain'].unknown_samples == baseline.assessments['accelerate'].unknown_samples == 1

    fixture = _fixture(unknown=initial, missing_fresh=((4.15, .25),))
    assert _prefer(fixture) is fixture[0]

    original, now, earlier = _fixture(unknown=initial)
    old = original.paired_road.assessments
    distinct = {key: assessment if key == 'maintain' else replace(assessment, unknown_samples=2)
                for key, assessment in old.items()}
    new = replace(original, paired_road=replace(original.paired_road, assessments=distinct))
    assert _prefer((new, now, earlier)) is new


def test_stop_reserve_needs_known_cells_even_after_nominal_destination():
    fixture = _fixture(speed=12., missing_fresh=((43., .25),), grid_step=.5)
    original, now, _ = fixture
    alternative = _candidate(original, 'ease_forward')
    assert alternative.trajectory.poses[-1, 0] + 3.5 < 43.
    assert first_step_stop_distance(alternative, now.motion, reserve_next_capture=True) + 3.5 > 43.
    assert _prefer(fixture, target=20.) is original


def test_supported_braking_is_not_overruled_to_restore_pace_in_an_obstacle_forecast():
    actor = ForecastObject('ahead', (7.5, 0., 1.), (.8, 1., 2.), 0., (0., 0.), .9)
    fixture = _fixture(actors=(actor,), refine=True)
    original = fixture[0]
    assert original.paired_road.ordered[0] == 'ease_off'
    rows = {item.candidate_id: item for item in original.base.diagnostics}
    assert rows['maintain'].first_overlap_s is not None
    assert rows['ease_brake_75'].first_overlap_s is None
    assert (_candidate(original, 'ease_brake_75').trajectory.poses[0, 0]
            > _candidate(original, 'ease_off').trajectory.poses[0, 0])
    assert _prefer(fixture) is original


def test_a_between_samples_held_step_objection_survives_clear_nominal_samples():
    actor = ForecastObject('near-side', (3.7503, .8, 1.), (.08, .1, 2.), 0., (0., 2.), .9)
    fixture = _fixture(actors=(actor,))
    original, current, _ = fixture
    assert all(item.first_overlap_s is None for item in original.base.diagnostics)
    assert held_step_clear(_candidate(original, 'maintain'), current.motion, (actor,))
    assert not held_step_clear(_candidate(original, 'accelerate'), current.motion, (actor,))
    assert not held_step_clear(_candidate(original, 'ease_forward'), current.motion, (actor,))
    assert _prefer(fixture) is original


def test_no_reordering_on_turn_stale_evidence_or_invalid_road():
    original, now, earlier = _fixture()
    wrapper = PaceTargetFast(lambda *_: original, 5.)
    turning = _snapshot('past', 500_000, -1., earlier.motion, yaw=.2)
    assert wrapper.nominate(original, now, turning).candidate_id is None
    wrong = _snapshot('other', now.ref_time_us, 0., now.motion)
    assert wrapper.nominate(original, wrong, earlier).disposition == 'unbound_forecast'
    for fields in ({'initial_offroad': True}, {'cycle_detected': True}):
        blocked = replace(original, paired_road=replace(original.paired_road, **fields))
        assert _prefer((blocked, now, earlier)) is blocked


def test_straight_motion_along_a_steady_slope_is_outside_the_flat_profile():
    original, now, earlier = _fixture()
    pitch = .2
    inclined = _snapshot('now', now.ref_time_us, 0., now.motion, pitch=pitch)
    inclined_earlier = _snapshot('past', earlier.ref_time_us, -cos(pitch), earlier.motion, pitch=pitch, z=sin(pitch))
    original = replace(original, scene=replace(original.scene, snapshot_sha256=inclined.content_sha256))
    wrapper = PaceTargetFast(lambda *_: original, 5.)
    assert wrapper.nominate(original, inclined, inclined_earlier).disposition == 'not_current_straight_history'
