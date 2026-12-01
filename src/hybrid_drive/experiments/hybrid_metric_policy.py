"""Independent metric corroboration for the same fixed Fast alternatives, for development."""
from dataclasses import asdict

import numpy as np

from hybrid_drive.contracts.slow import RiskStatus, SlowRequest
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS, _decision, _slow_result, replay_plan
from hybrid_drive.fast.forecast_proposals import _diagnose, _forecast_footprints, _ordered_objects
from hybrid_drive.safety.arbiter import SafetyArbiter


def sampled_actor_evidence(plan, actors):
    objects = _ordered_objects(actors)
    times = np.r_[0., plan.candidates[0].trajectory.times_s]
    footprints = _forecast_footprints(objects, times) if objects else None
    result = {}
    for candidate in plan.candidates:
        trajectory = candidate.trajectory
        if np.any(trajectory.poses[:, 1:] != 0):
            raise ValueError("The existing box-overlap proxy is defined only for straight longitudinal plans")
        points = np.r_[0., trajectory.poses[:, 0]]
        measured = _diagnose(candidate.candidate_id, points, times, footprints, objects)
        result[candidate.candidate_id] = asdict(measured)
    return result


def decide_with_metric(plan, motion, shared_evidence, actors):
    base = replay_plan(plan, motion, shared_evidence)
    first = base["arms"]["fast"]["selected_id"]
    preferred = base["arms"]["slow_unchecked"]["selected_id"]
    before = base["arms"]["hybrid"]
    diagnostics = sampled_actor_evidence(plan, actors)
    if first == preferred:
        reason, mask = "already_agrees", ()
    elif before["selected_id"] != preferred or not before["applied_veto_ids"]:
        reason, mask = "fast_geometry_guard", ()
    elif diagnostics[first]["first_overlap_s"] is None:
        reason, mask = "no_positive_independent_witness_on_fast_path", ()
    elif diagnostics[preferred]["first_overlap_s"] is not None:
        reason, mask = "independent_actor_interferes_with_alternative", ()
    else:
        reason, mask = "observed_actor_supports_relative_veto", tuple(before["applied_veto_ids"])

    # An absence of predicted contact is not a safety certificate.
    status = RiskStatus.VETO if mask else RiskStatus.UNKNOWN
    req = SlowRequest(plan.plan_id + "-metric", plan, 0., 2., plan.t_ref_s,
                      "relative-bridge-plus-independent-metric-rgb-v1")
    selected = SafetyArbiter(_LIMITS, _BRAKING).decide(
        plan, motion, now_monotonic_s=1., now_sim_s=plan.t_ref_s, request=req,
        result=_slow_result(req, status, mask), received_at_monotonic_s=1.,
    )
    return {
        "fast": base["arms"]["fast"], "shared_slow": base["arms"]["slow_unchecked"],
        "guarded_shared": before, "metric_joint": _decision(selected),
        "reason": reason, "independent_geometry": diagnostics,
        "scope": "fixed time-grid and measured two-frame actor velocity hypotheses, not continuous clearance",
    }
