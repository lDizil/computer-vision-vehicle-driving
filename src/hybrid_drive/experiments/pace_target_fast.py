"""Opt-in preference among existing straight Fast paths, not a clearance check."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.experiments.hybrid_replay import _LIMITS
from hybrid_drive.experiments.occlusion_action import (
    _HOLD_S, _held_profile, _supported_swept_strip, first_step_stop_distance, held_step_clear,
)
from hybrid_drive.fast.scene_fast_runtime import FastSceneResult
from hybrid_drive.neural.surround_features import SurroundFeatures
from hybrid_drive.safety.kinematics import check_kinematics


_MIN_MOVING_MPS = .30
_MAX_PROFILE_MPS = 20.
_PACE_EPS_MPS = 1e-8


@dataclass(frozen=True)
class PaceNomination:
    disposition: str
    candidate_id: str | None = None


class PaceTargetFast:
    """Restore a trusted moving speed only with supporting Fast evidence.

    Wrap the complete Fast producer (including any road and turn ranking).
    The bridge and arbiter still see the same bank, scene, and diagnostics;
    only the order consumed by the ordinary Fast selection can change.
    """

    def __init__(self, base, target_mps: float):
        if not callable(base):
            raise TypeError('Expected an existing Fast producer')
        target = finite_real(target_mps, 'target pace')
        if not _MIN_MOVING_MPS < target <= _MAX_PROFILE_MPS:
            raise ValueError('Target pace is outside the straight local profile')
        self._base, self._target = base, target

    def __call__(self, current: SurroundFeatures, previous: SurroundFeatures) -> FastSceneResult:
        result = self._base(current, previous)
        proposal = self.nominate(result, current.snapshot, previous.snapshot)
        if proposal.candidate_id is None:
            return result
        rank = result.paired_road
        ordering = (proposal.candidate_id, *(key for key in rank.ordered if key != proposal.candidate_id))
        return replace(result, paired_road=replace(rank, ordered=ordering))

    def nominate(self, result: FastSceneResult, current: CameraSnapshot,
                 previous: CameraSnapshot) -> PaceNomination:
        """Explain the decision on an already computed result without model work."""
        motion = current.motion
        if motion is None or not _MIN_MOVING_MPS <= motion.vx_mps < self._target:
            return PaceNomination('motion_outside_pace_profile')
        scene, rank = result.scene, result.paired_road
        if not _straight_history(current, previous):
            return PaceNomination('not_current_straight_history')
        if ((scene.snapshot_id, scene.snapshot_sha256, scene.ref_time_us)
                != (current.snapshot_id, current.content_sha256, current.ref_time_us)
                or scene.plan.candidates_hash != result.base.plan.candidates_hash):
            return PaceNomination('unbound_forecast')
        road, threshold = result.current_road, result.onroad_probability
        if rank.initial_offroad or rank.cycle_detected:
            return PaceNomination('baseline_road_objection')
        if road is None or threshold is None or not 0. < threshold <= 1.:
            return PaceNomination('missing_current_road')

        by_id = {candidate.candidate_id: candidate for candidate in scene.plan.candidates}
        dense = {item.candidate_id: item for item in result.base.diagnostics}
        if (len(rank.ordered) != len(by_id) or set(rank.ordered) != by_id.keys()
                or len(result.base.diagnostics) != len(by_id) or dense.keys() != by_id.keys()
                or rank.assessments.keys() != by_id.keys()):
            return PaceNomination('unbound_ranking')

        lead_id = rank.ordered[0]
        lead = by_id[lead_id]
        profile = _held_profile(lead, motion)
        if (profile is None or not check_kinematics(lead.trajectory, motion, _LIMITS).within_limits
                or not _nominal_clear(dense[lead_id]) or not held_step_clear(lead, motion, scene.boxes)):
            return PaceNomination('unsupported_baseline_step')
        lead_speed = _end_speed(profile)
        if lead_speed >= self._target:
            return PaceNomination('baseline_at_pace')

        baseline_road = rank.assessments[lead_id]
        road_losers = {comparison.right_id if comparison.winner_id == comparison.left_id else comparison.left_id
                       for comparison in rank.comparisons if comparison.winner_id is not None}
        best_id, best_speed = lead_id, lead_speed
        for key in rank.ordered[1:]:
            candidate = by_id[key]
            held = _held_profile(candidate, motion)
            if held is None or not check_kinematics(candidate.trajectory, motion, _LIMITS).within_limits:
                continue
            speed = _end_speed(held)
            if speed <= lead_speed + _PACE_EPS_MPS:
                continue
            if not _nominal_clear(dense[key]) or not held_step_clear(candidate, motion, scene.boxes):
                # Preserve active braking if any faster option meets a
                # forecast obstacle, including an option above the target.
                if profile[1] < -_PACE_EPS_MPS:
                    return PaceNomination('forecast_braking_unchanged')
                continue
            if not best_speed + _PACE_EPS_MPS < speed <= self._target or key in road_losers:
                continue
            evidence = rank.assessments[key]
            if (evidence.offroad_samples or evidence.unknown_samples > baseline_road.unknown_samples):
                continue
            stop = first_step_stop_distance(candidate, motion, reserve_next_capture=True)
            if stop is None:
                continue
            extent = max(stop, float(candidate.trajectory.poses[-1, 0]))
            # Unknown initial cells are common to both paths; keep that
            # metadata and require current-only evidence across all new cells.
            if _supported_swept_strip(road, threshold, extent):
                best_id, best_speed = key, speed

        if best_id == lead_id:
            return PaceNomination('no_supported_faster_step')
        return PaceNomination('pace_nominated', best_id)


def _straight_history(current: CameraSnapshot, previous: CameraSnapshot) -> bool:
    if (current.rig_id != previous.rig_id or current.snapshot_id == previous.snapshot_id
            or not 450_000 <= current.ref_time_us - previous.ref_time_us <= 550_000):
        return False
    now, old = current.ego_to_world, previous.ego_to_world
    rotation = now[:3, :3]
    if (np.linalg.norm(now[2, :2]) > .06 or np.linalg.norm(old[2, :2]) > .06
            or not np.allclose(rotation, old[:3, :3], atol=.01, rtol=0.)):
        return False
    x, y, z = rotation.T @ (now[:3, 3] - old[:3, 3])
    # Keep the declared straight actuator envelope and a flat local approach.
    return x > 0. and abs(y) <= .125 and abs(z) <= .05


def _nominal_clear(diagnostic):
    return diagnostic.first_overlap_s is None and diagnostic.overlap_sample_count == 0


def _end_speed(profile):
    speed, acceleration, _ = profile
    return max(0., speed + acceleration * _HOLD_S)
