"""Two measured scene hypotheses in Slow, followed by an object/time veto."""

from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import torch

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot, ViewDirection
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult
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
from hybrid_drive.safety.timed_veto import TimedVetoAudit, ground_timed_alternatives, guard_dense_switch


TIMED_MODEL_VERSION = 'two-visual-contexts-timed-v3'
SLOW_INPUT_ARMS = ('full', 'no_direct_side_rgb', 'no_fast_boxes', 'no_independent')

# The 20 Hz runtime pairs each capture with the one 0.5 s earlier.
_FEATURE_HISTORY_CAPACITY = 10
_FEATURE_HISTORY_BYTES = 64 * 1024**2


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
class _FeatureHistoryEntry:
    encoder: object
    encoded: SurroundFeatures
    version: int
    size_bytes: int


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
    dense_diagnostics: tuple | None = None
    fast_actors: tuple = ()

    def ground(self,request,eligible,offered):
        audit = ground_timed_alternatives(request,eligible,offered,self.shared,self.independent,self.visible,self.road_edges,
                                         agreement=self.agreement,unlocalized_shared=self.unlocalized_shared,
                                         unlocalized_independent=self.unlocalized_independent)
        # Dense geometry may reject a nomination, never create one or change Slow inputs.
        if self.dense_diagnostics is None or audit.disposition != 'applied':
            return audit
        return guard_dense_switch(request, audit, self.dense_diagnostics, self.fast_actors,
                                  self.independent_actors, self.unlocalized_shared, self.unlocalized_independent)


@dataclass(frozen=True)
class ObjectTimeAdvice:
    """The same ranking can be consumed with or without geometric authorization."""

    request: SlowRequest
    eligible: tuple[str, ...]
    proposed: str | None
    observation: _ScoredObservation

    def unguarded(self) -> SlowResult:
        lead = self.eligible[0] if self.eligible else None
        plan = self.request.plan
        return SlowResult(
            self.request.request_id, plan.snapshot_id, plan.plan_id, plan.candidates_hash, self.request.model_version,
            RiskStatus.VETO if self.proposed is not None else RiskStatus.NO_VETO,
            (lead,) if self.proposed is not None else (), preferred_candidate_id=self.proposed,
        )

    def grounded(self) -> TimedVetoAudit:
        # Only the actually proposed alternative may pass. Looking farther down
        # the ranking in D would compare different Slow proposals in C and D.
        offered = self.eligible
        if self.proposed is not None:
            offered = (self.proposed, *(name for name in offered if name != self.proposed))
        return self.observation.ground(self.request, self.eligible, offered)


class ObjectTimeHybrid:
    """Run the same learned relative head with independent visual priors.

    The two contexts borrow the same camera features, trajectory and road records.
    Independent boxes change only the second hypothesis, not Fast's plan or weights.
    ``compare`` is a recorded experiment. Live callers use ``prepare_fast``
    and ``inspect`` independently and submit a fresh real-clock request.
    """

    def __init__(self, encoder, fast, risk, language, observer, *, reuse_adjacent_features: bool = False,
                 feature_history_ticks: int = 1):
        if type(reuse_adjacent_features) is not bool:
            raise ValueError('Feature reuse requires an explicit frozen streaming profile')
        self.encoder = encoder
        self.fast = fast
        self.risk = risk
        self.language = language
        self.observer = observer
        if type(feature_history_ticks) is not int or not 1 <= feature_history_ticks <= _FEATURE_HISTORY_CAPACITY:
            raise ValueError('Feature history must fit the streaming window')
        self._feature_history_ticks = feature_history_ticks
        self._reuse_adjacent = reuse_adjacent_features
        self._feature_history: deque[_FeatureHistoryEntry] = deque()

    def prime_sensor_history(self, snapshot: CameraSnapshot) -> None:
        """Warm the frozen encoder using only the actual history capture."""
        if self._reuse_adjacent:
            encoder = self.encoder
            self._check_feature_history(encoder, snapshot)
            self._retain_features(encoder, encoder.encode(snapshot))

    @torch.no_grad()
    def prepare_fast(self, previous: CameraSnapshot, current: CameraSnapshot) -> PreparedObjectTime:
        """Produce the immutable plan without initializing the independent observation."""
        if previous.snapshot_id==current.snapshot_id:
            raise ValueError('A capture cannot be its own predecessor')
        motion = observed_planning_motion(current,previous)
        if not -.1<=motion.vx_mps<=60:
            raise OutOfPlanningEnvelope('Forward speed is outside the frozen planning envelope')
        encoder = self.encoder
        self._check_feature_history(encoder, current)
        prior_features = self._find_prior_features(previous)
        if prior_features is None:
            prior_features = encoder.encode(previous)
        prior_version = prior_features.feature_maps._version
        features, output, _ = route_surround_scene(current,encoder,lambda f:self.fast(f,prior_features),lambda *_:None)
        if prior_features.feature_maps._version != prior_version:
            raise ValueError('Fast modified the previous surround features in place')
        plan = _ordered_plan(output.scene,tuple(output.paired_road.ordered))
        self._retain_features(encoder,features)
        return PreparedObjectTime(previous,current,features,features.feature_maps._version,output,plan,
                                  replace(motion,vx_mps=max(0.,motion.vx_mps)))

    def _check_feature_history(self, encoder, current):
        if not self._feature_history:
            return
        last = self._feature_history[-1]
        snapshot = last.encoded.snapshot
        if last.encoder is not encoder or snapshot.rig_id != current.rig_id or snapshot.ref_time_us >= current.ref_time_us:
            self._feature_history.clear()

    def _find_prior_features(self, previous):
        for entry in self._feature_history:
            if entry.encoded.snapshot is previous:
                return entry.encoded if entry.encoded.feature_maps._version == entry.version else None
        return None

    def _retain_features(self, encoder, features):
        if not self._reuse_adjacent:
            return
        maps = features.feature_maps
        size_bytes = maps.numel() * maps.element_size() + sum(
            view.calibration.width * view.calibration.height * 3 for view in features.snapshot.views
        )
        if size_bytes > _FEATURE_HISTORY_BYTES:
            return
        total_bytes = sum(entry.size_bytes for entry in self._feature_history)
        # Keep capture order rather than promoting the hit: the next frame
        # needs the next-oldest available snapshot, not the most recent lookup.
        while (len(self._feature_history) >= self._feature_history_ticks
               or total_bytes + size_bytes > _FEATURE_HISTORY_BYTES):
            total_bytes -= self._feature_history.popleft().size_bytes
        self._feature_history.append(_FeatureHistoryEntry(encoder, features, maps._version, size_bytes))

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
                                        unlocalized_independent=e.unlocalized_independent, observation=e)
        return ObjectTimeComparison(ready.plan,ready.forecast.scene,ready.motion,decisions,e.sources)

    def inspect(self,prepared: PreparedObjectTime, independent_pair: Callable[[],tuple[CameraSnapshot,CameraSnapshot]],
                request: SlowRequest) -> TimedVetoAudit:
        """Return a bound descriptive audit; this worker never chooses a live action."""
        observation=self._inspect_observation(prepared,independent_pair,request)
        return self._timed_audit(prepared,request,observation)

    def advise(self, prepared: PreparedObjectTime, independent_pair, request: SlowRequest) -> ObjectTimeAdvice:
        observation = self._inspect_observation(prepared, independent_pair, request)
        eligible = tuple(c.candidate_id for c in prepared.plan.candidates
                         if check_kinematics(c.trajectory, prepared.motion, _LIMITS).within_limits)
        # Preserve the existing dual-context unguarded ranking. Safety Veto may
        # decline this nomination but cannot substitute a different nomination.
        ordered, _ = _rank_contexts(eligible, observation.shared_evidence, observation.independent_margins)
        proposal = ordered[0] if ordered and ordered[0] != eligible[0] else None
        return ObjectTimeAdvice(request, eligible, proposal, observation)

    @torch.no_grad()
    def ablate_slow_inputs(self, ready, independent_pair):
        """Shadow readouts only. All arms use the same prepared Fast bank and weights."""
        results = {}
        for arm in SLOW_INPUT_ARMS:
            evidence = self._observe_prepared(ready, independent_pair, input_arm=arm)
            eligible = tuple(c.candidate_id for c in ready.plan.candidates
                             if check_kinematics(c.trajectory, ready.motion, _LIMITS).within_limits)
            order, _ = _rank_contexts(eligible, evidence.shared_evidence, evidence.independent_margins)
            results[arm] = {'selected_id': order[0] if order else None, 'order': order,
                            'shared_margins': evidence.sources['shared_margins'],
                            'independent_margins': evidence.independent_margins,
                            'independent_status': evidence.sources['independent_status']}
        return results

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
    def _observe_prepared(self,ready,independent_pair,*,prelabel_observer=None,input_arm='full'):
        if input_arm not in SLOW_INPUT_ARMS:
            raise ValueError('Unknown Slow input diagnostic')
        features,output,plan,current = ready.features,ready.forecast,ready.plan,ready.current
        if features.feature_maps._version!=ready.feature_version:
            raise ValueError('Prepared Fast features were changed before Slow could inspect them')
        before, now = independent_pair()
        _same_capture(ready.previous,before)
        _same_capture(current,now)
        actors, observer = ((), {'status': 'independent_ablation'}) if input_arm == 'no_independent' else self.observer.observe(before,now)
        score_scene = replace(output.scene, boxes=()) if input_arm == 'no_fast_boxes' else output.scene
        cameras = (ViewDirection.FRONT, ViewDirection.REAR) if input_arm == 'no_direct_side_rgb' else None
        def regions(scene):
            return self._actor_regions(features,scene,current) if cameras is None else self._actor_regions(features,scene,current,cameras)

        shared_rois = regions(score_scene)
        independent = measure_timed_contacts(plan,actors)
        hypothesis,alternate,peer_rois,peer_scene_sha,selected = None,None,{},None,()
        if independent.actor_ids:
            selected = independent.actors_for_token_budget(_MAX_ACTORS)
            lookup = {actor.object_id:actor for actor in actors}
            hypothesis = replace(score_scene,boxes=tuple(lookup[key] for key in selected))
            peer_rois = regions(hypothesis)
        flag=None
        if prelabel_observer is not None:
            # Only observations and kinematics, before either Slow ranking.
            # The flag is not an input to any of the control decisions.
            flag=prelabel_observer(plan=plan,motion=ready.motion,limits=_LIMITS,previous=before,current=now,
                                   actors=tuple(actors),observer_audit=deepcopy(observer),peer_rois=dict(peer_rois),
                                   contacts=independent)
        order=tuple(c.candidate_id for c in plan.candidates)
        def score(scene):
            return self._scores(features, scene, order) if cameras is None else self._scores(features, scene, order, cameras=cameras)

        original=score(score_scene)
        if peer_rois:
            alternate=score(hypothesis)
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
                                  frozenset(unsure_shared),frozenset(unsure_peer),sources,tuple(actors),observer.get('rejections'),
                                  output.base.diagnostics,tuple(output.scene.boxes))

    def _scores(self, features, scene, paths, *, cameras=None):
        logits, = self.risk([RiskRequest(features,scene,paths,camera_directions=cameras)],self.language)
        return dict(zip(paths,logits.detach().cpu().tolist(),strict=True))

    def _actor_regions(self, features, scene, current, cameras=None):
        tokens = self.risk.bridge(features,scene) if cameras is None else self.risk.bridge(features,scene,camera_directions=cameras)
        if tokens.scene_sha256!=scene.content_sha256 or tokens.snapshot_sha256!=current.content_sha256:
            raise ValueError('Actor tokens lost their captured scene binding')
        return {r.actor_id:(r.camera_name,r.roi_xyxy) for r in tokens.records if r.kind=='actor' and r.valid}


def _ordered_plan(scene: FastScene, order: tuple[str, ...]) -> CandidateSet:
    candidates = {c.candidate_id:c for c in scene.plan.candidates}
    if len(order)!=len(candidates) or set(order)!=candidates.keys():
        raise ValueError('The risk head must see exactly the Fast candidates')
    return replace(scene.plan,candidates=tuple(candidates[name] for name in order))


def compare_timed_paths(plan, motion, shared_evidence, independent_margins, shared, independent, visual, road_edges, *,
                        agreement=None,unlocalized_shared=frozenset(),unlocalized_independent=frozenset(),
                        observation=None):
    original = replay_plan(plan,motion,shared_evidence)
    ineligible = set(original['kinematic_rejections'])
    eligible = tuple(c.candidate_id for c in plan.candidates if c.candidate_id not in ineligible)
    order,offered = _rank_contexts(eligible,shared_evidence,independent_margins)
    rank = {name:i for i,name in enumerate(order)}
    relative = {name:replace(row,risk_margin=float(rank.get(name,len(rank)))) for name,row in shared_evidence.items()}
    unguarded = replay_plan(plan,motion,relative)['arms']['slow_unchecked']

    request = SlowRequest(f'{plan.plan_id}-timed',plan,0.,2.,plan.t_ref_s,TIMED_MODEL_VERSION)
    if observation is None:
        audit = ground_timed_alternatives(request,eligible,offered,shared,independent,visual,road_edges,agreement=agreement,
                                         unlocalized_shared=unlocalized_shared,unlocalized_independent=unlocalized_independent)
    else:
        audit = observation.ground(request,eligible,offered)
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
