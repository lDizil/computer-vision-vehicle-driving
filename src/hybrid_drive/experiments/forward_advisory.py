"""A forecast hypothesis is rechecked on a new plan, never promoted to an old veto."""

from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, cos, sin
from time import monotonic

import numpy as np

from hybrid_drive.contracts._validation import finite_real, identifier
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult
from hybrid_drive.experiments.anchor_visibility import unresolved_anchor_boxes
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.experiments.object_time_hybrid import PreparedObjectTime
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.neural.scene_bridge import _select_camera
from hybrid_drive.safety.arbiter import ArbitrationDecision, SafetyArbiter
from hybrid_drive.safety.physical_track_agreement import _metric_relationship, _roi_observation, _visible_height
from hybrid_drive.safety.timed_contact import measure_timed_contacts


FORWARD_MODEL_VERSION = 'forward-risk-revalidated-v1'
CONTACT_MARGIN_M = .05
CLEARANCE_MARGIN_M = .25


@dataclass(frozen=True)
class WorldTrack:
    source_id: str
    center: tuple[float,float,float]
    velocity: tuple[float,float,float]
    size_wlh: tuple[float,float,float]
    heading: float
    confidence: float

    def __post_init__(self):
        identifier(self.source_id,'source actor ID')
        for field in ('center','velocity','size_wlh'):
            value=tuple(finite_real(v,f'world track {field}') for v in getattr(self,field))
            if len(value)!=3:
                raise ValueError('World tracks require three coordinates and extents')
            object.__setattr__(self,field,value)
        if (max(map(abs,self.center))>1e8 or max(map(abs,self.velocity))>100.
                or not (0.<min(self.size_wlh)<=max(self.size_wlh)<=100.)
                or not 0.<=finite_real(self.confidence,'forecast confidence')<=1.):
            raise ValueError('Invalid measured world track')
        finite_real(self.heading,'world heading')


@dataclass(frozen=True)
class ForecastEvent:
    """Lead time is in the simulation's capture domain, not the inference clock."""

    source_t_s: float
    source_capture_sha256: str
    independent_capture_sha256: str
    source_plan_sha256: str
    rig_id: str
    source_roi_sha256: str
    risk_start_s: float
    risk_end_s: float
    track: WorldTrack

    def __post_init__(self):
        if (not self.rig_id or not isinstance(self.track,WorldTrack)
                or any(not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value)
                       for value in (self.source_capture_sha256,self.independent_capture_sha256,
                                     self.source_plan_sha256,self.source_roi_sha256))):
            raise ValueError('Forecast events must retain captured provenance')
        start=finite_real(self.source_t_s,'forecast reference time')
        first=finite_real(self.risk_start_s,'forecast interval start')
        end=finite_real(self.risk_end_s,'forecast interval end')
        if not (0.<=start<first<=end<=start+6.):
            raise ValueError('Unbounded or noncausal forecast interval')


@dataclass(frozen=True)
class PublishedForecast:
    event: ForecastEvent
    epoch_id: str
    submitted_monotonic_s: float
    received_monotonic_s: float

    def __post_init__(self):
        identifier(self.epoch_id,'capture epoch')
        if not isinstance(self.event,ForecastEvent):
            raise ValueError('A publication must carry a typed forecast event')


@dataclass(frozen=True)
class AdviceReview:
    disposition: str
    arbitration: ArbitrationDecision
    remaining_lead_s: float | None = None
    matched_actor_id: str | None = None


def world_track(actor: ForecastObject,snapshot) -> WorldTrack:
    mat=snapshot.ego_to_world
    center=mat[:3,:3]@actor.center_xyz+mat[:3,3]
    velocity=mat[:3,:3]@[actor.velocity_xy[0],actor.velocity_xy[1],0.]
    direction=mat[:3,:3]@[cos(actor.yaw),sin(actor.yaw),0.]
    return WorldTrack(actor.object_id,tuple(map(float,center)),tuple(map(float,velocity)),actor.size_wlh,
                      atan2(direction[1],direction[0]),actor.confidence)


def localized_observation(actor,snapshot):
    selected=_select_camera(actor,tuple(v.calibration for v in snapshot.views))
    if selected is None:
        return None
    i,roi=selected
    if not (0.<roi[0]<roi[2]<1. and 0.<roi[1]<roi[3]<1.):
        return None
    return _roi_observation(snapshot.views[i].rgb,roi,roi)


def review_forecast(
    ready: PreparedObjectTime, publication: PublishedForecast, *, epoch_id: str,
    clock: Callable[[], float] = monotonic, max_wall_age_s: float = 6., minimum_lead_s: float = .5,
) -> AdviceReview:
    """Re-observe the same actor and nominate only a newly justified candidate."""
    now=finite_real(clock(),'current monotonic time')
    epoch=identifier(epoch_id,'capture epoch')
    max_age=finite_real(max_wall_age_s,'maximum wall age')
    lead_limit=finite_real(minimum_lead_s,'minimum useful lead')
    if max_age<=0 or lead_limit<=0:
        raise ValueError('Forecast review requires positive budgets')
    arb=SafetyArbiter(_LIMITS,_BRAKING)
    plan=ready.plan
    sim_s=ready.current.ref_time_us/1e6
    if ((plan.snapshot_id,plan.t_ref_s)!=(ready.current.snapshot_id,sim_s)
            or ready.forecast.scene.snapshot_sha256!=ready.current.content_sha256):
        raise ValueError('Review must use the current actual Fast plan')
    fast=arb.decide(plan,ready.motion,now_monotonic_s=now,now_sim_s=sim_s)
    event=publication.event
    lead=finite_real(event.risk_start_s,'forecast start')-sim_s
    end=finite_real(event.risk_end_s,'forecast end')
    sent=finite_real(publication.submitted_monotonic_s,'forecast submission')
    received=finite_real(publication.received_monotonic_s,'forecast receipt')
    source_t=finite_real(event.source_t_s,'forecast capture time')
    if source_t<0. or not 0.<=sent<=received<=now:
        return AdviceReview('invalid_forecast_clock',fast,lead)
    if now-sent>=max_age:
        return AdviceReview('expired_wall_age',fast,lead)
    if publication.epoch_id!=epoch:
        return AdviceReview('wrong_capture_epoch',fast,lead)
    if (event.rig_id!=ready.current.rig_id or sim_s<=source_t
            or ready.current.content_sha256==event.source_capture_sha256):
        return AdviceReview('not_a_new_compatible_view',fast,lead)
    if lead<lead_limit:
        return AdviceReview('risk_window_too_late',fast,lead)
    first=fast.selection.candidate_id
    valid=tuple(a.candidate_id for a in fast.selection.assessments if a.report.within_limits)
    if first is None or len(valid)<2:
        return AdviceReview('no_current_alternative',fast,lead)
    boxes=ready.forecast.scene.boxes
    assumed=_in_current_ego(event,ready.current,sim_s-source_t)
    if assumed is None:
        return AdviceReview('current_track_missing_or_ambiguous',fast,lead)
    matches=tuple(a for a in boxes if _metric_relationship(a,assumed) is not None
                  and abs(sin(a.yaw-assumed.yaw))<=.5)
    if len(matches)!=1:
        return AdviceReview('current_track_missing_or_ambiguous',fast,lead)
    match,=matches
    if not _visible_height(match) or localized_observation(match,ready.current) is None:
        return AdviceReview('no_current_actor_pixels',fast,lead,match.object_id)

    dx,dy,vx,vy,_,tolerance=_metric_relationship(match,assumed)
    # Agreement now is not enough if the two histories imply different
    # positions at the sampled event time.
    contacts=measure_timed_contacts(plan,boxes)
    pending=frozenset(unresolved_anchor_boxes(contacts,boxes,ready.current))
    if match.object_id in pending:
        return AdviceReview('unlocalized_current_overlap',fast,lead,match.object_id)
    actor_index=contacts.actor_ids.index(match.object_id)
    times=np.array(contacts.times_s)
    if end-sim_s>times[-1]:
        return AdviceReview('risk_window_outside_fresh_horizon',fast,lead,match.object_id)
    in_window=(times>=lead)&(times<=end-sim_s)
    original=contacts.gaps[contacts.candidate_ids.index(first),actor_index]
    risky=in_window & (original<=-CONTACT_MARGIN_M)
    same_event=np.hypot(dx+vx*times,dy+vy*times)<=tolerance
    if not (risky & same_event).any():
        return AdviceReview('forecast_risk_not_confirmed_on_current_plan',fast,lead,match.object_id)
    road=ready.forecast.paired_road
    road_vetoes={row.right_id if row.left_id==first else row.left_id
                 for row in road.comparisons if row.winner_id==first}
    new_choice=None
    best_risk=None
    for candidate_id in valid:
        if candidate_id==first or candidate_id in road_vetoes:
            continue
        road_first,road_alt=road.assessments[first],road.assessments[candidate_id]
        if (road_alt.offroad_samples>road_first.offroad_samples
                or (road_alt.first_offroad_s is not None and
                    (road_first.first_offroad_s is None or road_alt.first_offroad_s<road_first.first_offroad_s))):
            continue
        alt_frame=contacts.gaps[contacts.candidate_ids.index(candidate_id)]
        if (alt_frame[actor_index,risky]<CLEARANCE_MARGIN_M).any() or (alt_frame[:,in_window]<=0.).any():
            continue
        pair=contacts.compare(first,candidate_id,frozenset({match.object_id}),unlocalized_at_anchor=pending)
        if pair.introduced or pair.prolonged_initial_contact or pair.deepened_contact or pair.unresolved_initial_contact:
            continue
        risk=contacts.residual_risk(candidate_id,frozenset(contacts.actor_ids),pending)
        if best_risk is None or risk<best_risk:
            best_risk,new_choice=risk,candidate_id
    if new_choice is None:
        return AdviceReview('no_supported_fresh_change',fast,lead,match.object_id)

    checked_at=finite_real(clock(),'verified monotonic time')
    if checked_at<now:
        return AdviceReview('invalid_forecast_clock',fast,lead,match.object_id)
    if checked_at-sent>=max_age:
        return AdviceReview('expired_wall_age',fast,lead,match.object_id)

    # Mint a local same-frame result *after* verifying geometry. The old
    # publication contains no candidate mask and cannot supply these fields.
    req=SlowRequest(f'{plan.plan_id}-forward-check',plan,checked_at,min(checked_at+.05,sent+max_age),
                    sim_s,FORWARD_MODEL_VERSION)
    result=SlowResult(req.request_id,plan.snapshot_id,plan.plan_id,plan.candidates_hash,req.model_version,
        RiskStatus.VETO,(first,),f'Current observation confirms the scheduled risk for {match.object_id}.',
        preferred_candidate_id=new_choice)
    applied=arb.decide(plan,ready.motion,now_monotonic_s=checked_at,now_sim_s=sim_s,request=req,result=result,
                       received_at_monotonic_s=checked_at)
    finished_at=finite_real(clock(),'arbitration completed time')
    if finished_at<checked_at:
        return AdviceReview('invalid_forecast_clock',fast,lead,match.object_id)
    if finished_at>=req.deadline_monotonic_s:
        return AdviceReview('expired_during_arbitration',fast,lead,match.object_id)
    return AdviceReview('applied_fresh_forecast' if applied.slow.used else 'rejected_fresh_nomination',
                        applied,lead,match.object_id)


def _in_current_ego(event,snapshot,age_s):
    t=event.track
    i=invert_pose(snapshot.ego_to_world)
    xyz=(np.asarray(t.center)+age_s*np.asarray(t.velocity))@i[:3,:3].T+i[:3,3]
    vel=i[:3,:3]@t.velocity
    if max(map(abs,xyz))>10_000. or max(map(abs,vel))>100.:
        return None
    axis=i[:3,:3]@[cos(t.heading),sin(t.heading),0.]
    return ForecastObject(t.source_id,tuple(map(float,xyz)),t.size_wlh,atan2(axis[1],axis[0]),
                          tuple(map(float,vel[:2])),t.confidence)
