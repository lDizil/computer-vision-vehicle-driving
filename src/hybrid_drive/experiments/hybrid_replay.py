"""Offline Fast/Bridge/Slow/Veto comparison over the sealed 131-window transfer run.

Model output is a relative preference, not a calibrated collision probability.
This experiment never changes the default agent or reads evaluator truth.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import atan2
from pathlib import Path

from hybrid_drive.assets.files import AtomicFile
from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.bounded_io import canonical_json, decode_json, read_bounded, require_hex
from hybrid_drive.experiments.frozen_transfer_protocol import CHECKPOINT_SHA256, PREDICTION_SCHEMA
from hybrid_drive.geometry.rigid import rigid_transform
from hybrid_drive.safety.arbiter import ArbitrationDecision, SafetyArbiter
from hybrid_drive.safety.fallback import BrakingConfig
from hybrid_drive.safety.kinematics import KinematicLimits


PREDICTION_SHA256 = "a3f0f73733367cc7223588342475ee78b851cd3214f0e4b59243bfdc8275ae04"
INPUT_SHA256 = "fccd1af31b66c40ff76c62447aacdd6f01f1f431298ceac188b06ce3f05a7360"
DECISION_SCHEMA = "mv-offline-hybrid-decisions-v1"
_WINDOW_COUNT = 131
_LIMITS = KinematicLimits(.5, 20, 8, 20)
_BRAKING = BrakingConfig(4, 4)
_MODEL = "frozen-bridge-pythia-relative"
_POLICY = {
    "mode": "sealed_real_predictions_offline_replay", "planning_profiles": "longitudinal_only",
    "kinematics": asdict(_LIMITS), "braking": asdict(_BRAKING),
    "motion": "prior pair mean forward speed as used by Fast; lateral speed and acceleration set to zero",
    "time": "fixed virtual clocks; not a real-time or latency test",
    "arm_fast": "first kinematically admissible in frozen Fast order",
    "arm_slow_unchecked": "relative order only, lowest Slow margin among admissible candidates",
    "arm_hybrid": "same relative preference; refuse an alternative with unknown Fast evidence or earlier predicted contact",
    "mask": "only preceding admissible candidates; the preferred candidate and frozen plan geometry remain unchanged",
    "future_truth_in_input": False, "road_qualified": False,
}


@dataclass(frozen=True)
class CandidateEvidence:
    risk_margin: float
    fast_overlap_s: float | None
    fast_axis_gap_m: float | None

    def __post_init__(self):
        finite_real(self.risk_margin, "risk_margin")
        if self.fast_axis_gap_m is not None:
            finite_real(self.fast_axis_gap_m, "fast_axis_gap_m")
        if self.fast_overlap_s is not None:
            overlap = finite_real(self.fast_overlap_s, "fast_overlap_s")
            if not 0 <= overlap <= 2.5 or self.fast_axis_gap_m is None:
                raise ValueError("Overlap must identify a sampled time with known Fast geometry")


def replay_plan(plan: CandidateSet, motion: EgoMotion, evidence: dict[str, CandidateEvidence]) -> dict:
    """Decide from one immutable plan in all three arms with identical limits."""
    if (set(evidence) != {c.candidate_id for c in plan.candidates}
            or any(not isinstance(row, CandidateEvidence) for row in evidence.values())):
        raise ValueError("Evidence must cover exactly the candidates of this plan")
    arbiter = SafetyArbiter(_LIMITS, _BRAKING)
    now = {"now_sim_s": plan.t_ref_s, "now_monotonic_s": 1.0}
    base = arbiter.decide(plan, motion, **now)
    eligible = [a.candidate_id for a in base.selection.assessments if a.report.within_limits]
    preferred = min(eligible, key=lambda name: evidence[name].risk_margin, default=None)
    lead = base.selection.candidate_id
    status = RiskStatus.NO_VETO
    mask = ()
    reason = "slow_agrees"
    if len(eligible) < 2:
        status, reason = RiskStatus.UNKNOWN, "no_competing_admissible_candidate"
    elif preferred != lead:
        status = RiskStatus.VETO
        mask = tuple(eligible[:eligible.index(preferred)])
        reason = _check_alternative(evidence[lead], evidence[preferred])

    request = SlowRequest(
        request_id=f"{plan.plan_id}-relative", plan=plan,
        submitted_at_monotonic_s=0., deadline_monotonic_s=2.,
        valid_until_sim_s=plan.t_ref_s, model_version=_MODEL,
    )
    unchecked = arbiter.decide(
        plan, motion, **now, request=request,
        result=_slow_result(request, status, mask), received_at_monotonic_s=1.,
    )
    if status is RiskStatus.VETO and reason != "relative_mask_applied":
        status, mask = RiskStatus.UNKNOWN, ()
    guarded = arbiter.decide(
        plan, motion, **now, request=request,
        result=_slow_result(request, status, mask), received_at_monotonic_s=1.,
    )
    return {
        "arms": {"fast": _decision(base), "slow_unchecked": _decision(unchecked), "hybrid": _decision(guarded)},
        "guard": {"requested_id": preferred, "reason": reason},
        "kinematic_rejections": [a.candidate_id for a in base.selection.assessments if not a.report.within_limits],
    }


def _check_alternative(base: CandidateEvidence, alternative: CandidateEvidence) -> str:
    if base.fast_axis_gap_m is None or alternative.fast_axis_gap_m is None:
        return "insufficient_fast_geometry"
    after = alternative.fast_overlap_s
    before = base.fast_overlap_s
    if after is not None and (before is None or after < before):
        return "earlier_fast_forecast_contact"
    return "relative_mask_applied"


def _slow_result(request: SlowRequest, status: RiskStatus, mask: tuple[str, ...]) -> SlowResult:
    plan = request.plan
    return SlowResult(
        request_id=request.request_id, snapshot_id=plan.snapshot_id, plan_id=plan.plan_id,
        candidates_hash=plan.candidates_hash, model_version=request.model_version,
        status=status, vetoed_candidate_ids=mask,
    )


def _decision(decision: ArbitrationDecision) -> dict:
    return {
        "selected_id": decision.selection.candidate_id, "status": decision.selection.status.value,
        "slow_disposition": decision.slow.disposition.value,
        "applied_veto_ids": [a.candidate_id for a in decision.selection.assessments if a.vetoed],
    }


def replay_hybrid(predictions: Path, observations: Path, output: Path) -> dict:
    """Reproduce decision-stage behavior from fingerprints of actual prior model inference."""
    predictions_raw = read_bounded(Path(predictions), 4 * 1024**2)
    inputs_raw = read_bounded(Path(observations), 8 * 1024**2)
    if sha256(predictions_raw).hexdigest() != PREDICTION_SHA256 or sha256(inputs_raw).hexdigest() != INPUT_SHA256:
        raise ValueError("Expected the exact sealed real prediction run and its input-only index")
    payload, inputs = decode_json(predictions_raw), decode_json(inputs_raw)
    if (payload["schema"] != PREDICTION_SCHEMA or payload["input_sha256"] != INPUT_SHA256
            or payload["checkpoint_sha256"] != CHECKPOINT_SHA256 or payload["future_annotations_mounted"] is not False
            or len(payload["rows"]) != _WINDOW_COUNT or len(inputs["anchors"]) != _WINDOW_COUNT):
        raise ValueError("Inconsistent frozen prediction provenance")

    rows, seen = [], set()
    for row, anchor in zip(payload["rows"], inputs["anchors"], strict=True):
        token = anchor["sample_token"]
        now = inputs["frames"][token]
        previous_token, = anchor["history_tokens"]
        before = inputs["frames"][previous_token]
        if (token in seen or token != row["sample_token"] or row["status"] != "ok"
                or now["ref_time_us"] != row["ref_time_us"]
                or not (now["recording"] == anchor["recording"] == before["recording"] == row["recording"])):
            raise ValueError("Reordered, duplicate or unsupported window in the frozen transfer capture")
        seen.add(token)
        plan, motion, evidence = _bound_plan(row, now, before)
        rows.append({
            **{name: row[name] for name in (
                "sample_token", "recording", "ref_time_us", "snapshot_sha256", "scene_sha256"
            )},
            "candidate_ids": [c.candidate_id for c in plan.candidates],
            "plan_hash": plan.candidates_hash,
            **replay_plan(plan, motion, evidence),
        })
    body = canonical_json({
        "schema": DECISION_SCHEMA, "prediction_sha256": PREDICTION_SHA256, "input_sha256": INPUT_SHA256,
        "windows": len(rows), "policy": _POLICY, "rows": rows,
    }) + b"\n"
    with AtomicFile(output) as f:
        f.out.write(body)
        f.commit()
    return {"decisions_sha256": sha256(body).hexdigest(), "windows": len(rows)}


def _bound_plan(row: dict, current: dict, previous: dict) -> tuple[CandidateSet, EgoMotion, dict[str, CandidateEvidence]]:
    require_hex(row["snapshot_sha256"], 64, "snapshot")
    require_hex(row["scene_sha256"], 64, "scene")
    now_pose = rigid_transform(current["ego_to_world"], "current ego pose")
    old_pose = rigid_transform(previous["ego_to_world"], "past ego pose")
    dt = (current["ref_time_us"] - previous["ref_time_us"]) / 1e6
    if not 0 < dt <= 1:
        raise ValueError("Require an observed predecessor from the same recent recording")
    speed = float(now_pose[:3, 0] @ (now_pose[:3, 3] - old_pose[:3, 3])) / dt
    if not -.1 <= speed <= 60:
        raise ValueError("Motion differs from the frozen Fast planning envelope")
    candidates = tuple(
        Candidate(c["candidate_id"], Trajectory(c["poses"], c["dt_s"])) for c in row["candidates"]
    )
    evidence = {
        c["candidate_id"]: CandidateEvidence(c["margins"]["trained"], c["fast_overlap_s"], c["fast_axis_gap_m"])
        for c in row["candidates"]
    }
    plan = CandidateSet(
        plan_id=f"replay-{row['scene_sha256']}", snapshot_id=row["sample_token"], t_ref_s=row["ref_time_us"] / 1e6,
        reference_pose=Pose2D(float(now_pose[0, 3]), float(now_pose[1, 3]), atan2(now_pose[1, 0], now_pose[0, 0])),
        candidates=candidates,
    )
    return plan, EgoMotion(max(0., speed), 0., 0., 0.), evidence
