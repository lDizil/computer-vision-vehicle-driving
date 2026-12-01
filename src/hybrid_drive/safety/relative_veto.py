"""Evaluate a Slow preference against the geometry of the same two paths."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from hybrid_drive.contracts._validation import finite_real, identifier
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult


_NEAR_GAP_M = 1.0  # About half the proxy ego width: not a road safety margin.
_RESOLVED_GAIN_M = 0.5


@dataclass(frozen=True)
class PathMeasurement:
    """Sampled oriented-footprint evidence, not a collision probability."""

    first_overlap_s: float | None
    min_axis_gap_m: float | None

    def __post_init__(self):
        if self.min_axis_gap_m is None:
            if self.first_overlap_s is not None:
                raise ValueError("An overlap requires measured geometry")
            return
        gap = finite_real(self.min_axis_gap_m, "min_axis_gap_m")
        if self.first_overlap_s is None:
            if gap <= 0:
                raise ValueError("A nonpositive gap requires an overlap time")
            return
        if finite_real(self.first_overlap_s, "first_overlap_s") < 0 or gap > 1e-9:
            raise ValueError("Overlap time and gap must describe a touching or overlapping footprint")


@dataclass(frozen=True)
class SceneMeasurements:
    """Bound by the caller to measurements from a particular capture and plan."""

    snapshot_id: str
    ref_time_s: float
    plan_id: str
    candidates_hash: str
    paths: Mapping[str, PathMeasurement]
    road_preference_edges: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        identifier(self.snapshot_id, "snapshot_id")
        identifier(self.plan_id, "plan_id")
        finite_real(self.ref_time_s, "ref_time_s")
        paths = dict(self.paths)
        for name, measurement in paths.items():
            identifier(name, "candidate_id")
            if not isinstance(measurement, PathMeasurement):
                raise ValueError("Expected a typed measurement for each path")
        edges = tuple(tuple(edge) for edge in self.road_preference_edges)
        if any(len(edge)!=2 or edge[0]==edge[1] or not set(edge)<=paths.keys() for edge in edges):
            raise ValueError("Road comparisons must refer to distinct measured candidates")
        object.__setattr__(self, "road_preference_edges", edges)
        object.__setattr__(self, "paths", MappingProxyType(paths))

    def matches(self, plan: CandidateSet) -> bool:
        if (self.snapshot_id, self.ref_time_s, self.plan_id, self.candidates_hash) != (
                plan.snapshot_id, plan.t_ref_s, plan.plan_id, plan.candidates_hash):
            return False
        horizon = plan.candidates[0].trajectory.times_s[-1]
        return self.paths.keys() == {c.candidate_id for c in plan.candidates} and all(
            path.first_overlap_s is None or path.first_overlap_s <= horizon for path in self.paths.values())


class Grounding(str, Enum):
    NO_SWITCH = "no_switch"
    NO_ELIGIBLE_ALTERNATIVE = "no_eligible_alternative"
    INVALID_PROPOSAL = "invalid_proposal"
    WRONG_SCENE = "wrong_scene"
    NO_SUPPORTED_PATH = "no_supported_path"
    FAST_ALTERNATIVE_CONFLICT = "fast_alternative_conflict"
    FAST_ROAD_CONFLICT = "fast_road_conflict"
    INDEPENDENT_ALTERNATIVE_CONFLICT = "independent_alternative_conflict"
    NO_INDEPENDENT_MEASUREMENT = "no_independent_measurement"
    INCONCLUSIVE = "inconclusive"
    INTERMEDIATE_NOT_WORSE = "intermediate_not_worse"
    SUPPORTS_CONTACT_REMOVAL = "supports_contact_removal"
    SUPPORTS_SEPARATION_INCREASE = "supports_separation_increase"


@dataclass(frozen=True)
class CounterfactualAudit:
    fast_id: str | None
    alternative_id: str | None
    grounding: Grounding
    fast_pair: tuple[PathMeasurement, PathMeasurement] | None
    independent_pair: tuple[PathMeasurement, PathMeasurement] | None
    ungrounded_id: str | None
    response: SlowResult


def ground_relative_veto(
    request: SlowRequest, proposal: SlowResult, eligible_ids: tuple[str, ...],
    fast: SceneMeasurements, independent: SceneMeasurements | None,
) -> CounterfactualAudit:
    """Authorize at most a switch to an existing eligible candidate.

    The arbiter still owns timing and execution. A model's explanation text
    cannot ground a mask. Lack of a measured conflict cannot prove clearance.
    """
    plan = request.plan
    checked_order = tuple(c.candidate_id for c in plan.candidates if c.candidate_id in eligible_ids)
    if checked_order != eligible_ids:
        raise ValueError("Eligible candidates must retain the order of the current plan")
    lead = eligible_ids[0] if eligible_ids else None
    try:
        proposal.validate_for(request)
    except ValueError:
        return _audit(request, lead, None, Grounding.INVALID_PROPOSAL)
    if proposal.status is not RiskStatus.VETO:
        status = RiskStatus.NO_VETO if eligible_ids and proposal.status is RiskStatus.NO_VETO else RiskStatus.UNKNOWN
        return _audit(request, lead, lead, Grounding.NO_SWITCH, status=status)

    prefix_len = len(proposal.vetoed_candidate_ids)
    if proposal.vetoed_candidate_ids != eligible_ids[:prefix_len]:
        return _audit(request, lead, None, Grounding.INVALID_PROPOSAL)
    if prefix_len >= len(eligible_ids):
        return _audit(request, lead, None, Grounding.NO_ELIGIBLE_ALTERNATIVE)
    alternative = eligible_ids[prefix_len]
    if not fast.matches(plan) or (independent is not None and not independent.matches(plan)):
        return _audit(request, lead, alternative, Grounding.WRONG_SCENE)

    shared_pair = fast.paths[lead], fast.paths[alternative]
    peer_pair = (independent.paths[lead], independent.paths[alternative]) if independent is not None else None
    if independent is not None and all(fast.paths[name].first_overlap_s is not None
                                       and independent.paths[name].first_overlap_s is not None for name in eligible_ids):
        reason = Grounding.NO_SUPPORTED_PATH
    elif shared_pair[1].first_overlap_s is not None:
        reason = Grounding.FAST_ALTERNATIVE_CONFLICT
    elif any((name, alternative) in fast.road_preference_edges for name in proposal.vetoed_candidate_ids):
        reason = Grounding.FAST_ROAD_CONFLICT
    else:
        reason = _assess_independent(peer_pair)
    supported = reason in (Grounding.SUPPORTS_CONTACT_REMOVAL, Grounding.SUPPORTS_SEPARATION_INCREASE)
    if supported:
        # A prefix is how the arbiter reaches the preferred path. Do not remove
        # another eligible option unless it also compares worse on measured geometry.
        for name in proposal.vetoed_candidate_ids[1:]:
            if not _increases_separation(independent.paths[name], peer_pair[1]):
                return _audit(request, lead, alternative, Grounding.INTERMEDIATE_NOT_WORSE,
                              shared_pair, peer_pair, ungrounded_id=name)
    return _audit(request, lead, alternative, reason, shared_pair, peer_pair,
                  status=RiskStatus.VETO if supported else RiskStatus.UNKNOWN,
                  mask=proposal.vetoed_candidate_ids if supported else ())


def _assess_independent(pair: tuple[PathMeasurement, PathMeasurement] | None) -> Grounding:
    if pair is None:
        return Grounding.NO_INDEPENDENT_MEASUREMENT
    before, after = pair
    if after.first_overlap_s is not None:
        return Grounding.INDEPENDENT_ALTERNATIVE_CONFLICT
    a, b = before.min_axis_gap_m, after.min_axis_gap_m
    if a is None or b is None:
        return Grounding.NO_INDEPENDENT_MEASUREMENT
    if before.first_overlap_s is not None:
        return Grounding.SUPPORTS_CONTACT_REMOVAL
    if a <= _NEAR_GAP_M and _increases_separation(before, after):
        return Grounding.SUPPORTS_SEPARATION_INCREASE
    return Grounding.INCONCLUSIVE


def _increases_separation(before: PathMeasurement, after: PathMeasurement) -> bool:
    a, b = before.min_axis_gap_m, after.min_axis_gap_m
    return (a is not None and b is not None and after.first_overlap_s is None
            and (before.first_overlap_s is not None or b - a >= _RESOLVED_GAIN_M))


def _audit(request, lead, alternative, reason, shared=None, peer=None, *,
           status=RiskStatus.UNKNOWN, mask=(), ungrounded_id=None):
    plan = request.plan
    question = "No counterfactual switch."
    if lead is not None and alternative is not None and alternative != lead:
        question = f"What if we choose {alternative!r} instead of {lead!r}?"
    evidence = ""
    if peer is not None:
        evidence = f" Independent sampled axis gaps (m): {peer[0].min_axis_gap_m!r} → {peer[1].min_axis_gap_m!r}."
    if ungrounded_id is not None:
        evidence += f" No measured improvement over {ungrounded_id!r}."
    response = SlowResult(
        request.request_id, plan.snapshot_id, plan.plan_id, plan.candidates_hash,
        request.model_version, status, mask, f"{question} {reason.value}.{evidence}",
    )
    return CounterfactualAudit(lead, alternative, reason, shared, peer, ungrounded_id, response)
