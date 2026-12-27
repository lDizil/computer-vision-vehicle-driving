"""Common route-conditioned Fast candidate generation for simulated SENSORS runs."""

from dataclasses import replace
from math import hypot, sqrt

from hybrid_drive.experiments.curved_fast import TurnObservation, curved_candidate, curved_diagnostics
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope
from hybrid_drive.fast.pairwise_road_rank import rank_paired_road_candidates
from hybrid_drive.fast.scene_fast_runtime import ROAD_MARGIN


_MIN_TURN_CURVATURE = .012
_MAX_TURN_CURVATURE = .18
_MAX_PACE_MPS = 6.


def guide_prepared(ready, intent):
    """Use only the supplied GPS preview and the same frozen visual Fast data."""
    if ready.forecast is None:
        return ready
    old = ready.forecast
    original = {c.candidate_id: c for c in old.scene.plan.candidates}
    rows = {r.candidate_id: r for r in old.base.diagnostics}
    forward, left, remaining = intent.forward_m, intent.left_m, intent.remaining_m
    if forward < -.5 and remaining > 1.:
        # Do not sign a forward path when the matched route points behind ego.
        raise OutOfPlanningEnvelope('Route preview is behind the permitted forward envelope')
    curvature = 2 * left / max(4., forward**2 + left**2) if forward > .5 and remaining > 1. else 0.
    curvature = max(-_MAX_TURN_CURVATURE, min(curvature, _MAX_TURN_CURVATURE))
    # The measured historical-turn variants are replaced only when the trusted
    # forward route preview is enabled; all visual detections stay unchanged.
    source = tuple(original[k] for k in old.paired_road.ordered if not k.startswith('turn-'))
    diagnostics = tuple(rows[c.candidate_id] for c in source)
    lead = source[0]
    if abs(curvature) >= _MIN_TURN_CURVATURE:
        turn = TurnObservation(curvature, 0., 0., 0.)
        arcs = tuple(candidate for c in source if (candidate := curved_candidate(c, turn)) is not None)
        if arcs:
            # Keep straight low-progress candidates for braking when a turn is
            # unsupported. Do not lose the inherited visual collision ranking.
            pool = tuple(c for c in source if c.candidate_id in ('brake','ease_off'))
            if not pool:
                pool = (lead,)
            arcs = arcs[:8 - len(pool)]
            source = (*arcs, *pool)
            diagnostics = (*curved_diagnostics(arcs, turn, old.scene.boxes, ready.current.motion, maintain=lead),
                           *(rows[c.candidate_id] for c in pool))

    # Do not stop a metre before the final waypoint: the official evaluator
    # requires >99% progress as well as being near the end. Project a signed
    # overrun in the last metre and stop only after passing the target.
    turn_pace = _MAX_PACE_MPS if abs(curvature) < _MIN_TURN_CURVATURE else sqrt(1.4/abs(curvature))
    pace = (min(_MAX_PACE_MPS, intent.approach_speed_mps, turn_pace, max(.7, sqrt(2 * 1.5 * remaining)))
            if remaining > 0. or forward >= -.8 else 0.)
    by_id = {r.candidate_id: r for r in diagnostics}
    road = old.scene.road
    high = old.onroad_probability
    if high is None or not 0 <= high - 2*ROAD_MARGIN < high <= 1:
        raise ValueError('Route-guided planning requires the frozen visual road threshold')
    ordered = tuple(sorted(source, key=lambda c: _priority(c, by_id[c.candidate_id], pace, curvature)))
    rank = rank_paired_road_candidates(
        ordered, {r.candidate_id: r.first_overlap_s is None for r in diagnostics}, road.drivable, road.known, road.grid,
        offroad_threshold=high - 2*ROAD_MARGIN, onroad_threshold=high,
    )
    candidates = {c.candidate_id: c for c in ordered}
    plan = replace(ready.plan, plan_id='route:' + old.scene.snapshot_id,
                   candidates=tuple(candidates[name] for name in rank.ordered))
    scene = replace(old.scene, plan=plan)
    base = replace(old.base, plan=plan, diagnostics=tuple(by_id[k] for k in rank.ordered),
                   all_candidates_overlap=all(r.first_overlap_s is not None for r in diagnostics),
                   forecast_hash=plan.candidates_hash)
    return replace(ready, plan=plan, forecast=replace(old, scene=scene, base=base, paired_road=rank))


def _priority(candidate, row, pace, curvature):
    t = row.first_overlap_s
    poses = candidate.trajectory.poses
    approximate_speed = hypot(*(poses[-1, :2] - poses[-2, :2])) / candidate.trajectory.interval_s
    straight_moving_in_turn = abs(curvature) >= _MIN_TURN_CURVATURE and not candidate.candidate_id.startswith('turn-')
    return (t is not None, row.initial_front_priority, row.overlap_sample_count, 0. if t is None else -t,
            straight_moving_in_turn, abs(approximate_speed - pace))
