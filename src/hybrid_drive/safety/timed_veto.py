"""Ground a change of the Fast preference in paired object/time evidence."""

from dataclasses import dataclass, replace

from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult
from hybrid_drive.safety.physical_track_agreement import BlockedPathsWitness, TrackAgreement
from hybrid_drive.safety.timed_contact import ContactContrast, TimedContacts, measure_timed_contacts


@dataclass(frozen=True)
class PairAudit:
    skipped_candidate: str
    shared: ContactContrast
    independent: ContactContrast
    road_conflict: bool


@dataclass(frozen=True)
class AlternativeAudit:
    candidate_id: str
    verdict: str
    pairs: tuple[PairAudit, ...]
    residual_risk: tuple[tuple[int,float],tuple[int,float]] | None = None


@dataclass(frozen=True)
class TimedVetoAudit:
    fast_id: str | None
    ranked_alternatives: tuple[AlternativeAudit, ...]
    common_initial_risk: bool
    unavoidable_future_times_s: tuple[float, ...]
    unlinked_common_times_s: tuple[float, ...]
    blocking_witnesses: tuple[BlockedPathsWitness, ...]
    disposition: str
    result: SlowResult


def ground_timed_alternatives(
    request: SlowRequest, eligible: tuple[str, ...], slow_order: tuple[str, ...],
    shared: TimedContacts, independent: TimedContacts, visual_actor_ids: frozenset[str],
    road_edges: frozenset[tuple[str, str]], *, agreement: TrackAgreement | None = None,
    unlocalized_shared: frozenset[str] = frozenset(), unlocalized_independent: frozenset[str] = frozenset(),
) -> TimedVetoAudit:
    """Nominate one supported alternative without vetoing unrelated options.

    Geometry is only a constant-velocity hypothesis at sampled time points.
    A textual statement or a common current overlap cannot authorize an action.
    """
    plan = request.plan
    plan_order = tuple(c.candidate_id for c in plan.candidates if c.candidate_id in eligible)
    if eligible!=plan_order or len(slow_order)!=len(eligible) or set(slow_order)!=set(eligible):
        raise ValueError('Slow must rank exactly the eligible paths of the current plan')
    lead = eligible[0] if eligible else None
    if (not shared.matches(plan) or not independent.matches(plan) or shared.times_s!=independent.times_s
            or not visual_actor_ids<=set(independent.actor_ids)):
        return _result(request,lead,'wrong_scene')
    if agreement is not None and (agreement.shared is not shared or agreement.independent is not independent
            or any(pair.independent_actor_id not in visual_actor_ids for pair in agreement.matches)):
        return _result(request,lead,'wrong_scene')
    if not eligible:
        return _result(request,None,'no_eligible_path')
    for source,pending in ((shared,unlocalized_shared),(independent,unlocalized_independent)):
        anchor_ids={name for name,gap in zip(source.actor_ids,source.gaps[0,:,0],strict=True) if gap<=0.}
        if not pending<=anchor_ids:
            return _result(request,lead,'wrong_scene')

    initial = bool((shared.gaps[0,:,0]<=0.).any() or (independent.gaps[0,:,0]<=0.).any())
    common = tuple(sorted(shared.common_future_contacts(eligible,frozenset(shared.actor_ids)) &
                          independent.common_future_contacts(eligible,visual_actor_ids)))
    witnesses = tuple(w for w in agreement.corroborated_blocks(eligible)
                      if w.shared_actor_id not in unlocalized_shared and w.independent_actor_id not in unlocalized_independent) if agreement else ()
    linked = tuple(sorted({w.t_s for w in witnesses}))
    unlinked = tuple(sorted(set(common)-set(linked)))
    if witnesses:
        return _result(request,lead,'no_supported_path',initial=initial,
                       common=linked,unlinked=unlinked,witnesses=witnesses)
    if slow_order[0]==lead:
        status = RiskStatus.UNKNOWN if unlinked else RiskStatus.NO_VETO
        return _result(request,lead,'no_switch',initial=initial,status=status,unlinked=unlinked)

    attempted = []
    all_shared = frozenset(shared.actor_ids)
    for alternative in slow_order:
        if alternative==lead:
            break
        pairs = (PairAudit(lead,shared.compare(lead,alternative,all_shared,unlocalized_at_anchor=unlocalized_shared),
                           independent.compare(lead,alternative,visual_actor_ids,unlocalized_at_anchor=unlocalized_independent),
                           (lead,alternative) in road_edges),)
        verdict = _verdict(pairs)
        residual=None
        if verdict=='supported':
            residual=(shared.residual_risk(alternative,all_shared,unlocalized_shared),
                      independent.residual_risk(alternative,visual_actor_ids,unlocalized_independent))
        attempted.append(AlternativeAudit(alternative,verdict,pairs,residual))
    supported=[a for a in attempted if a.residual_risk is not None]
    for viable in supported:
        if not any(_dominates(other.residual_risk,viable.residual_risk) for other in supported):
            return _result(request,lead,'applied',tuple(attempted),initial,status=RiskStatus.VETO,mask=(lead,),
                           preferred=viable.candidate_id,unlinked=unlinked)
    return _result(request,lead,'no_grounded_switch',tuple(attempted),initial,unlinked=unlinked)


def guard_dense_switch(request, audit, diagnostics, fast_actors, independent_actors,
                       unlocalized_shared=frozenset(), unlocalized_independent=frozenset()):
    """Veto an already supported switch when new conflicting evidence occurs between waypoints."""
    audit.result.validate_for(request)
    lead, name = audit.fast_id, audit.result.preferred_candidate_id
    if audit.disposition != 'applied' or not lead or not name:
        return audit
    sources = []
    for actors, unknown in ((fast_actors, unlocalized_shared), (independent_actors, unlocalized_independent)):
        dense = measure_timed_contacts(request.plan, actors, diagnostics=diagnostics)
        sources.append(dense.compare(lead, name, frozenset(), unlocalized_at_anchor=unknown))
    pair = PairAudit(lead, *sources, False)
    reason = _conflict((pair,))
    if reason is None:
        return audit
    rows = tuple(replace(item, verdict='dense_'+reason, pairs=(pair,), residual_risk=None)
                 if item.candidate_id==name else item for item in audit.ranked_alternatives)
    return _result(request, lead, 'no_grounded_switch', rows, audit.common_initial_risk,
                   common=audit.unavoidable_future_times_s, unlinked=audit.unlinked_common_times_s)


def _dominates(a,b):
    # Each source orders contact-sample count first, then signed clearance.
    # Don't trade a worse forecast in one source against the other. The
    # original learned order breaks ties among remaining admissible choices.
    return a!=b and a[0]<=b[0] and a[1]<=b[1]


def _conflict(pairs: tuple[PairAudit, ...]) -> str | None:
    if any(p.road_conflict for p in pairs):
        return 'fast_road_conflict'
    if any(p.shared.introduced for p in pairs):
        return 'fast_new_contact'
    if any(p.shared.prolonged_initial_contact for p in pairs):
        return 'fast_initial_contact_persists'
    if any(p.shared.deepened_contact for p in pairs):
        return 'fast_deeper_contact'
    if any(p.independent.introduced for p in pairs):
        return 'independent_new_contact'
    if any(p.independent.prolonged_initial_contact for p in pairs):
        return 'independent_initial_contact_persists'
    if any(p.independent.deepened_contact for p in pairs):
        return 'independent_deeper_contact'
    return None


def _verdict(pairs: tuple[PairAudit, ...]) -> str:
    reason = _conflict(pairs)
    if reason:
        return reason
    if not all(p.independent.supports_switch for p in pairs):
        return 'independent_support_missing'
    return 'supported'


def _result(request,lead,disposition,attempted=(),initial=False,*,common=(),unlinked=(),witnesses=(),
            status=RiskStatus.UNKNOWN,mask=(),preferred=None):
    if status is RiskStatus.VETO:
        applied = next(a for a in attempted if a.candidate_id==preferred)
        pair = applied.pairs[0]
        witness = pair.independent.removed or pair.independent.increased_gap
        text = (f'What if {applied.candidate_id!r} replaces {lead!r}? Independent track {witness.actor_id} '
                f'at +{witness.t_s:g}s: sampled axis gap {witness.before_gap_m:.2f} → '
                f'{witness.alternative_gap_m:.2f}m. This is a forecast, not verified clearance.')
    elif witnesses:
        witness = witnesses[0]
        text = (f'Both versions predict a sampled contact for all alternatives at +{witness.t_s:g}s with linked '
                f'tracks {witness.shared_actor_id} and {witness.independent_actor_id} in {witness.camera}.')
    else:
        text = f'Counterfactual comparison: {disposition}.'
    plan = request.plan
    result = SlowResult(request.request_id, plan.snapshot_id, plan.plan_id, plan.candidates_hash,
                        request.model_version,status,mask,text,preferred_candidate_id=preferred)
    return TimedVetoAudit(lead,attempted,initial,common,unlinked,witnesses,disposition,result)
