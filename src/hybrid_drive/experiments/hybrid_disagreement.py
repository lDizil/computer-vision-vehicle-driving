"""Paired replay of grounded relative veto on the original proposals."""

from dataclasses import asdict

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS, _decision, _slow_result, CandidateEvidence, replay_plan
from hybrid_drive.safety.arbiter import SafetyArbiter
from hybrid_drive.safety.relative_veto import Grounding, PathMeasurement, SceneMeasurements, ground_relative_veto


MODEL_VERSION = "relative-bridge-with-grounded-counterfactual-v2"


def replay_disagreement(
    plan: CandidateSet, motion: EgoMotion, evidence: dict[str, CandidateEvidence],
    independent: SceneMeasurements | None, *, road_preference_edges: tuple[tuple[str, str], ...] = (),
) -> dict:
    base = replay_plan(plan, motion, evidence)
    request, grounded = _assess_disagreement(plan, evidence, independent, base, road_preference_edges)
    final = SafetyArbiter(_LIMITS, _BRAKING).decide(
        plan, motion, now_monotonic_s=1., now_sim_s=plan.t_ref_s, request=request,
        result=grounded.response, received_at_monotonic_s=1.,
    )
    selected = _decision(final)
    if grounded.grounding is Grounding.NO_SUPPORTED_PATH:
        selected.update(selected_id=None, status="no_supported_path")
    return {**base, "arms":base["arms"] | {"grounded":selected}, "counterfactual":asdict(grounded)}


def _assess_disagreement(
    plan: CandidateSet, evidence: dict[str, CandidateEvidence], independent: SceneMeasurements | None,
    base: dict, road_preference_edges: tuple[tuple[str, str], ...],
):
    request = SlowRequest(f"{plan.plan_id}-counterfactual", plan, 0., 2., plan.t_ref_s, MODEL_VERSION)
    rejected = set(base["kinematic_rejections"])
    eligible = tuple(c.candidate_id for c in plan.candidates if c.candidate_id not in rejected)
    mask = tuple(base["arms"]["slow_unchecked"]["applied_veto_ids"])
    status = RiskStatus.VETO if mask else RiskStatus.NO_VETO if len(eligible) > 1 else RiskStatus.UNKNOWN
    fast = SceneMeasurements(plan.snapshot_id, plan.t_ref_s, plan.plan_id, plan.candidates_hash, {
        name: PathMeasurement(row.fast_overlap_s, row.fast_axis_gap_m) for name, row in evidence.items()
    }, road_preference_edges)
    return request, ground_relative_veto(request, _slow_result(request, status, mask), eligible, fast, independent)


def bind_independent(
    plan: CandidateSet, diagnostics: dict, *, reference_snapshot_id: str, reference_time_s: float,
) -> SceneMeasurements:
    return SceneMeasurements(reference_snapshot_id, reference_time_s, plan.plan_id, plan.candidates_hash, {
        key: PathMeasurement(value["first_overlap_s"], value["min_axis_gap_m"]) for key,value in diagnostics.items()
    })
