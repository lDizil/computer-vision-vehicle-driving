"""Two measured scene hypotheses in Slow, followed by an object/time veto."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import torch

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.contracts.slow import SlowRequest
from hybrid_drive.experiments.anchor_visibility import unresolved_anchor_boxes
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS, _decision, CandidateEvidence, replay_plan
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope, _same_capture
from hybrid_drive.experiments.stop_resume import predicted_strip_clear
from hybrid_drive.fast.metric_bev import observed_planning_motion
from hybrid_drive.fast.scene_fast_runtime import FastSceneResult
from hybrid_drive.fast.scene_payload import FastScene
from hybrid_drive.neural.paired_scene_risk import RiskRequest
from hybrid_drive.neural.scene_bridge import _MAX_ACTORS
from hybrid_drive.neural.surround_features import SurroundFeatures, route_surround_scene
from hybrid_drive.safety.arbiter import SafetyArbiter
from hybrid_drive.safety.kinematics import check_kinematics
from hybrid_drive.safety.physical_track_agreement import TrackAgreement, match_observed_tracks
from hybrid_drive.safety.timed_contact import TimedContacts, measure_timed_contacts
from hybrid_drive.safety.timed_veto import TimedVetoAudit, ground_timed_alternatives


TIMED_MODEL_VERSION = 'two-visual-contexts-timed-v3'


@dataclass(frozen=True)
class ObjectTimeComparison:
    plan: CandidateSet
    scene: FastScene
    motion: EgoMotion
    decisions: dict
    slow_sources: dict


@dataclass(frozen=True, eq=False)
class PreparedObjectTime:
    previous: CameraSnapshot
    current: CameraSnapshot
    features: SurroundFeatures
    feature_version: int
    forecast: FastSceneResult
    plan: CandidateSet
    motion: EgoMotion


@dataclass(frozen=True, eq=False)
class _AdjacentFeatures:
    encoder: object
    encoded: SurroundFeatures
    version: int


@dataclass(frozen=True)
class _ScoredObservation:
    shared_evidence: dict[str, CandidateEvidence]
    independent_margins: dict[str, float] | None
    shared: TimedContacts
    independent: TimedContacts
    visible: frozenset[str]
    road_edges: frozenset[tuple[str,str]]
    agreement: TrackAgreement
    unlocalized_shared: frozenset[str]
    unlocalized_independent: frozenset[str]
    sources: dict
    independent_actors: tuple
    independent_rejections: dict | None

    def ground(self,request,eligible,offered):
        return ground_timed_alternatives(request,eligible,offered,self.shared,self.independent,self.visible,self.road_edges,
                                         agreement=self.agreement,unlocalized_shared=self.unlocalized_shared,
                                         unlocalized_independent=self.unlocalized_independent)


class ObjectTimeHybrid:
    """Run the same learned relative head with independent visual priors.

    The two contexts borrow the same camera features, trajectory and road records.
    Independent boxes change only the second hypothesis, not Fast's plan or weights.
    ``compare`` is a recorded experiment. Live callers use ``prepare_fast``
    and ``inspect`` independently and submit a fresh real-clock request.
    """

    def __init__(self, encoder, fast, risk, language, observer, *, reuse_adjacent_features: bool = False):
        if type(reuse_adjacent_features) is not bool:
            raise ValueError('Adjacent reuse requires an explicit frozen streaming profile')
        self.encoder = encoder
        self.fast = fast
        self.risk = risk
        self.language = language
        self.observer = observer
        self._reuse_adjacent = reuse_adjacent_features
        self._adjacent: _AdjacentFeatures | None = None

    def prime_sensor_history(self, snapshot: CameraSnapshot) -> None:
        """Use a real history-only capture to warm the opt-in frozen streaming encoder."""
        if self._reuse_adjacent:
            self._adjacent = None
            features = self.encoder.encode(snapshot)
            self._retain_features(self.encoder,features)

    @torch.no_grad()
    def prepare_fast(self, previous: CameraSnapshot, current: CameraSnapshot) -> PreparedObjectTime:
        """Produce the immutable plan without initializing the independent observation."""
        if previous.snapshot_id==current.snapshot_id:
            raise ValueError('A capture cannot be its own predecessor')
        motion = observed_planning_motion(current,previous)
        if not -.1<=motion.vx_mps<=60:
            raise OutOfPlanningEnvelope('Forward speed is outside the frozen planning envelope')
        encoder, old = self.encoder, self._adjacent
        self._adjacent = None
        if (old is not None and old.encoder is encoder and old.encoded.snapshot is previous
                and old.encoded.feature_maps._version == old.version):
            prior_features = old.encoded
        else:
            prior_features = encoder.encode(previous)
        prior_version = prior_features.feature_maps._version
        features, output, _ = route_surround_scene(current,encoder,lambda f:self.fast(f,prior_features),lambda *_:None)
        if prior_features.feature_maps._version != prior_version:
            raise ValueError('Fast modified the previous surround features in place')
        plan = _ordered_plan(output.scene,tuple(output.paired_road.ordered))
        self._retain_features(encoder,features)
        return PreparedObjectTime(previous,current,features,features.feature_maps._version,output,plan,
                                  replace(motion,vx_mps=max(0.,motion.vx_mps)))

    def _retain_features(self, encoder, features):
        if self._reuse_adjacent:
            self._adjacent = _AdjacentFeatures(encoder,features,features.feature_maps._version)

    def compare(self, previous: CameraSnapshot, current: CameraSnapshot,
                independent_pair: Callable[[],tuple[CameraSnapshot,CameraSnapshot]], *,
                prelabel_observer: Callable[...,dict] | None = None) -> ObjectTimeComparison:
        ready = self.prepare_fast(previous,current)
        return self.compare_prepared(ready,independent_pair,prelabel_observer=prelabel_observer)

    def compare_prepared(self, ready: PreparedObjectTime,
                         independent_pair: Callable[[],tuple[CameraSnapshot,CameraSnapshot]], *,
                         prelabel_observer: Callable[...,dict] | None = None) -> ObjectTimeComparison:
        """Use exactly this Fast plan across research modes, without preparing it again."""
        if not isinstance(ready,PreparedObjectTime):
            raise TypeError('Expected one actual prepared Fast observation')
        e = self._observe_prepared(ready,independent_pair,prelabel_observer=prelabel_observer)
        decisions = compare_timed_paths(ready.plan,ready.motion,e.shared_evidence,e.independent_margins,e.shared,e.independent,
                                        e.visible,e.road_edges,agreement=e.agreement,unlocalized_shared=e.unlocalized_shared,
                                        unlocalized_independent=e.unlocalized_independent)
        return ObjectTimeComparison(ready.plan,ready.forecast.scene,ready.motion,decisions,e.sources)

    def inspect(self,prepared: PreparedObjectTime, independent_pair: Callable[[],tuple[CameraSnapshot,CameraSnapshot]],
                request: SlowRequest) -> TimedVetoAudit:
        """Return a bound descriptive audit; this worker never chooses a live action."""
        observation=self._inspect_observation(prepared,independent_pair,request)
        return self._timed_audit(prepared,request,observation)

    def inspect_resume(self,ready,independent_pair,request,nomination):
        """One independently processed current pair, shared with the normal Veto."""
        before,now=independent_pair()
        if (nomination.snapshot_sha256,nomination.rgb_sha256,nomination.plan_sha256)!=(
                ready.current.content_sha256,now.content_sha256,ready.plan.candidates_hash):
            raise ValueError('Restart proposal does not match the current captures and plan')
        e=self._inspect_observation(ready,lambda:(before,now),request)
        audit=self._timed_audit(ready,request,e)
        if e.sources['independent_status']!='pair_observed' or not e.independent_actors or not e.visible:
            return audit,'independent_observation_unavailable'
        # The pinned observer aggregates unresolved detections by reason,
        # without their locations. A far matched track is not proof that
        # these unresolved detections are outside the swept corridor.
        if (not isinstance(e.independent_rejections,dict)
                or any(type(n) is not int or n!=0 for n in e.independent_rejections.values())):
            return audit,'unlocalized_independent_detections'
        candidate,=tuple(c for c in ready.plan.candidates if c.candidate_id==nomination.candidate_id)
        if not predicted_strip_clear(candidate,e.independent_actors):
            return audit,'independent_forecast_conflicts'
        return audit,'independent_checked'

    def _inspect_observation(self,ready,independent_pair,request):
        if request.plan.candidates_hash!=ready.plan.candidates_hash or request.model_version!=TIMED_MODEL_VERSION:
            raise ValueError('Inspect only the actual requested prepared plan')
        return self._observe_prepared(ready,independent_pair)

    @staticmethod
    def _timed_audit(ready,request,e):
        plan,motion = ready.plan,ready.motion
        eligible = tuple(c.candidate_id for c in plan.candidates if check_kinematics(c.trajectory,motion,_LIMITS).within_limits)
        _,offered = _rank_contexts(eligible,e.shared_evidence,e.independent_margins)
        return e.ground(request,eligible,offered)

    @torch.no_grad()
    def _observe_prepared(self,ready,independent_pair,*,prelabel_observer=None):
        features,output,plan,current = ready.features,ready.forecast,ready.plan,ready.current
        if features.feature_maps._version!=ready.feature_version:
            raise ValueError('Prepared Fast features were changed before Slow could inspect them')
        before, now = independent_pair()
        _same_capture(ready.previous,before)
        _same_capture(current,now)
        actors, observer = self.observer.observe(before,now)

        shared_rois = self._actor_regions(features,output.scene,current)
        independent = measure_timed_contacts(plan,actors)
        hypothesis,alternate,peer_rois,peer_scene_sha,selected = None,None,{},None,()
        if independent.actor_ids:
            selected = independent.actors_for_token_budget(_MAX_ACTORS)
            lookup = {actor.object_id:actor for actor in actors}
            hypothesis = replace(output.scene,boxes=tuple(lookup[key] for key in selected))
            peer_rois = self._actor_regions(features,hypothesis,current)
        flag=None
        if prelabel_observer is not None:
            # Only observations and kinematics, before either Slow ranking.
            # The flag is not an input to any of the control decisions.
            flag=prelabel_observer(plan=plan,motion=ready.motion,limits=_LIMITS,previous=before,current=now,
                                   actors=tuple(actors),observer_audit=deepcopy(observer),peer_rois=dict(peer_rois),
                                   contacts=independent)
        order=tuple(c.candidate_id for c in plan.candidates)
        original=self._scores(features,output.scene,order)
        if peer_rois:
            alternate=self._scores(features,hypothesis,order)
            peer_scene_sha=hypothesis.content_sha256
        if features.feature_maps._version!=ready.feature_version:
            raise ValueError('Slow modified the prepared Fast features in place')
        visible = frozenset(peer_rois)
        shared = measure_timed_contacts(plan,output.scene.boxes)
        agreement = match_observed_tracks(shared,independent,output.scene.boxes,actors,shared_rois,peer_rois,snapshot=current)
        unsure_shared=unresolved_anchor_boxes(shared,output.scene.boxes,current)
        unsure_peer=unresolved_anchor_boxes(independent,actors,current)
        geometry = {row.candidate_id:row for row in output.base.diagnostics}
        evidence = {key:CandidateEvidence(value,geometry[key].first_overlap_s,geometry[key].min_axis_gap_m)
                    for key,value in original.items()}
        roads = frozenset((row.winner_id,row.right_id if row.left_id==row.winner_id else row.left_id)
                          for row in output.paired_road.comparisons if row.winner_id is not None)
        sources = {'shared_scene_sha256':output.scene.content_sha256,'independent_scene_sha256':peer_scene_sha,
                   'shared_margins':original,'independent_margins':alternate,'selected_peer_actors':selected,
                   'visual_actor_ids':sorted(visible),'independent_observed_tracks':len(independent.actor_ids),
                   'independent_snapshot_sha256':now.content_sha256,'independent_status':observer['status'],
                   'absolute_track_matches':[asdict(m) for m in agreement.matches],
                   'unlocalized_initial_shared':unsure_shared,'unlocalized_initial_independent':unsure_peer,
                   'absolute_track_source_sha256':agreement.snapshot_sha256}
        if prelabel_observer is not None:
            sources['prelabel_observation']=flag
        return _ScoredObservation(evidence,alternate,shared,independent,visible,roads,agreement,
                                  frozenset(unsure_shared),frozenset(unsure_peer),sources,tuple(actors),observer.get('rejections'))

    def _scores(self, features, scene, paths):
        logits, = self.risk([RiskRequest(features,scene,paths)],self.language)
        return dict(zip(paths,logits.detach().cpu().tolist(),strict=True))

    def _actor_regions(self, features, scene, current):
        tokens = self.risk.bridge(features,scene)
        if tokens.scene_sha256!=scene.content_sha256 or tokens.snapshot_sha256!=current.content_sha256:
            raise ValueError('Actor tokens lost their captured scene binding')
        return {r.actor_id:(r.camera_name,r.roi_xyxy) for r in tokens.records if r.kind=='actor' and r.valid}


def _ordered_plan(scene: FastScene, order: tuple[str, ...]) -> CandidateSet:
    candidates = {c.candidate_id:c for c in scene.plan.candidates}
    if len(order)!=len(candidates) or set(order)!=candidates.keys():
        raise ValueError('The risk head must see exactly the Fast candidates')
    return replace(scene.plan,candidates=tuple(candidates[name] for name in order))


def compare_timed_paths(plan, motion, shared_evidence, independent_margins, shared, independent, visual, road_edges, *,
                        agreement=None,unlocalized_shared=frozenset(),unlocalized_independent=frozenset()):
    original = replay_plan(plan,motion,shared_evidence)
    ineligible = set(original['kinematic_rejections'])
    eligible = tuple(c.candidate_id for c in plan.candidates if c.candidate_id not in ineligible)
    order,offered = _rank_contexts(eligible,shared_evidence,independent_margins)
    rank = {name:i for i,name in enumerate(order)}
    relative = {name:replace(row,risk_margin=float(rank.get(name,len(rank)))) for name,row in shared_evidence.items()}
    unguarded = replay_plan(plan,motion,relative)['arms']['slow_unchecked']

    request = SlowRequest(f'{plan.plan_id}-timed',plan,0.,2.,plan.t_ref_s,TIMED_MODEL_VERSION)
    audit = ground_timed_alternatives(request,eligible,offered,shared,independent,visual,road_edges,agreement=agreement,
                                   unlocalized_shared=unlocalized_shared,unlocalized_independent=unlocalized_independent)
    applied = SafetyArbiter(_LIMITS,_BRAKING).decide(plan,motion,now_monotonic_s=1.,now_sim_s=plan.t_ref_s,
                                           request=request,result=audit.result,received_at_monotonic_s=1.)
    grounded = _decision(applied)
    if audit.disposition=='no_supported_path':
        grounded.update(status='no_supported_path',selected_id=None)
    return {'arms':{'fast':original['arms']['fast'],'original_slow':original['arms']['slow_unchecked'],
                    'dual_slow_unchecked':unguarded,'timed_hybrid':grounded},
            'joint_order':order,'audited_order':offered,'counterfactual':asdict(audit)}


def _rank_contexts(eligible,shared_evidence,independent_margins):
    shared_margins = {name:row.risk_margin for name,row in shared_evidence.items()}
    order = _fused_order(eligible,shared_margins,independent_margins)
    return order,_alternative_order(eligible,order,shared_margins,independent_margins)


def _alternative_order(eligible, consensus_order, shared_margins, peer_margins):
    if not eligible or peer_margins is None:
        return consensus_order
    lead=eligible[0]
    before=consensus_order[:consensus_order.index(lead)]
    proposed=set(before)
    for margins in (shared_margins,peer_margins):
        proposed.update(name for name in eligible if margins[name]<margins[lead])
    # A preference in either context asks a question; only the checked
    # object/time geometry can nominate the alternative in the arbiter.
    return tuple(name for name in consensus_order if name in proposed)+tuple(name for name in consensus_order if name not in proposed)


def _fused_order(eligible, first, second):
    if second is not None and first.keys()!=second.keys():
        raise ValueError('The two visual contexts must compare the same candidate IDs')
    ranks = []
    for margins in (first,) if second is None else (first,second):
        values = sorted(eligible,key=margins.__getitem__)
        rank,last = {},None
        for i,candidate in enumerate(values):
            value = finite_real(margins[candidate],'relative Slow margin')
            rank[candidate] = rank[last] if last is not None and value==margins[last] else i
            last = candidate
        ranks.append(rank)
    return tuple(sorted(eligible,key=lambda key:sum(source[key] for source in ranks)))
