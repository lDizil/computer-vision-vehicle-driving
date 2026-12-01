"""A forecast hypothesis is rechecked on a new plan, never promoted to an old veto."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import atan2, cos, nextafter, sin
from time import monotonic

import numpy as np

from hybrid_drive.contracts._validation import finite_real, identifier
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult
from hybrid_drive.experiments.anchor_visibility import unresolved_anchor_boxes
from hybrid_drive.experiments.camera_reobservation import (
    CameraReobservation, VisualSeed, localized_region, reobserve_actor,
)
from hybrid_drive.experiments.forward_zone import review_contact_zone
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.experiments.metric_region_support import DepthAssociation, MetricFrameLease, associate_metric_pair
from hybrid_drive.experiments.object_time_hybrid import PreparedObjectTime
from hybrid_drive.experiments.occlusion_action import ShadowChoice, review_shadow_choice
from hybrid_drive.experiments.occlusion_geometry import SurfaceWitness, consistent_rear, inspect_shadow
from hybrid_drive.experiments.stereo_screen import (
    MeasuredScreen, comparable_screen_shape, observe_screens, shadow_line_from_surface,
)
from hybrid_drive.experiments.stop_resume import same_wire_rgb
from hybrid_drive.experiments.live_hybrid import _same_capture
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.safety.arbiter import ArbitrationDecision, SafetyArbiter
from hybrid_drive.safety.physical_track_agreement import _metric_relationship, _visible_height
from hybrid_drive.safety.timed_contact import measure_timed_contacts


FORWARD_MODEL_VERSION = 'forward-risk-revalidated-v1'
ZONE_MODEL_VERSION = 'forward-risk-zone-v1'
OCCLUSION_MODEL_VERSION = 'forward-shadow-lab-v1'
SURFACE_MODEL_VERSION = 'forward-surface-lab-v1'
SPARSE_SURFACE_MODEL_VERSION = 'forward-surface-sparse-lab-v1'
METRIC_MODEL_VERSION = 'forward-risk-depth-surface-v1'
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
    source_region: VisualSeed
    risk_start_s: float
    risk_end_s: float
    track: WorldTrack

    def __post_init__(self):
        if (not self.rig_id or not isinstance(self.track,WorldTrack) or not isinstance(self.source_region,VisualSeed)
                or any(not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value)
                       for value in (self.source_capture_sha256,self.independent_capture_sha256,
                                     self.source_plan_sha256))):
            raise ValueError('Forecast events must retain captured provenance')
        start=finite_real(self.source_t_s,'forecast reference time')
        first=finite_real(self.risk_start_s,'forecast interval start')
        end=finite_real(self.risk_end_s,'forecast interval end')
        if not (0.<=start<first<=end<=start+6.):
            raise ValueError('Unbounded or noncausal forecast interval')

    @property
    def source_roi_sha256(self):
        return self.source_region.rgb_sha256


@dataclass(frozen=True)
class OcclusionForecast(ForecastEvent):
    source_surfaces: tuple[SurfaceWitness, ...]

    def __post_init__(self):
        super().__post_init__()
        if (not self.source_surfaces or any(not isinstance(s, SurfaceWitness)
                or s.capture_sha256 != self.independent_capture_sha256
                or s.frame_time_us != round(self.source_t_s * 1e6) for s in self.source_surfaces)
                or any(self.track.velocity)):
            raise ValueError('A shadow advisory needs a captured stationary surface hypothesis')


@dataclass(frozen=True)
class SurfaceOcclusionForecast(ForecastEvent):
    source_screen: MeasuredScreen
    world_anchor: tuple[float, float, float]

    def __post_init__(self):
        super().__post_init__()
        anchor=tuple(finite_real(x,'screen world center') for x in self.world_anchor)
        if (not isinstance(self.source_screen,MeasuredScreen) or len(anchor)!=3
                or self.source_screen.snapshot_sha256!=self.independent_capture_sha256
                or self.source_screen.frame_time_us!=round(self.source_t_s*1e6)
                or any(self.track.velocity)):
            raise ValueError('A surface advisory requires a bound measured screen')
        object.__setattr__(self,'world_anchor',anchor)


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
    camera: CameraReobservation | None = None
    metric: DepthAssociation | None = None
    shadow: ShadowChoice | None = None
    no_path_until_monotonic_s: float | None = None


def world_track(actor: ForecastObject,snapshot) -> WorldTrack:
    mat=snapshot.ego_to_world
    center=mat[:3,:3]@actor.center_xyz+mat[:3,3]
    velocity=mat[:3,:3]@[actor.velocity_xy[0],actor.velocity_xy[1],0.]
    direction=mat[:3,:3]@[cos(actor.yaw),sin(actor.yaw),0.]
    return WorldTrack(actor.object_id,tuple(map(float,center)),tuple(map(float,velocity)),actor.size_wlh,
                      atan2(direction[1],direction[0]),actor.confidence)


def review_forecast(
    ready: PreparedObjectTime, publication: PublishedForecast, *, epoch_id: str,
    clock: Callable[[], float] = monotonic, max_wall_age_s: float = 6., minimum_lead_s: float = .5,
    camera_history: tuple = (), metric_lease: MetricFrameLease | None = None,
    use_conflict_zone: bool = False, occlusion_capture=None, require_viable_stop: bool = False,
    use_sparse_surface: bool = False,
) -> AdviceReview:
    """Recheck the hazard and nominate only a newly justified candidate."""
    if (type(use_conflict_zone) is not bool or (use_conflict_zone and metric_lease is not None)
            or (occlusion_capture is not None and (use_conflict_zone or metric_lease is not None))
            or type(require_viable_stop) is not bool or type(use_sparse_surface) is not bool
            or ((require_viable_stop or use_sparse_surface) and
                (occlusion_capture is None or not isinstance(publication.event,SurfaceOcclusionForecast)))
            or (require_viable_stop and use_sparse_surface)):
        raise ValueError('Select one explicit forecast confirmation strategy')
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
    occlusion=isinstance(event,(OcclusionForecast,SurfaceOcclusionForecast))
    if occlusion != (occlusion_capture is not None):
        return AdviceReview('wrong_forecast_confirmation_strategy',fast,lead)
    if (not occlusion and lead<lead_limit) or (occlusion and sim_s>=end):
        return AdviceReview('risk_window_too_late',fast,lead)
    first=fast.selection.candidate_id
    valid=tuple(a.candidate_id for a in fast.selection.assessments if a.report.within_limits)
    if first is None or (len(valid)<2 and not require_viable_stop):
        return AdviceReview('no_current_alternative',fast,lead)
    def nominate(preference, observed, version, rationale, lease=None):
        checked_at=finite_real(clock(),'verified monotonic time')
        if checked_at<now:
            return observed('invalid_forecast_clock')
        if checked_at-sent>=max_age:
            return observed('expired_wall_age')
        if lease is not None and (rejected:=lease.check(checked_at,lead,lead_limit)):
            return observed(rejected)

        # Mint a local same-frame result *after* verifying geometry. The old
        # publication contains no candidate mask and cannot supply these fields.
        approval_until=min(checked_at+.05,sent+max_age)
        if lease is not None:
            metric_until=nextafter(lease.valid_until(lead,lead_limit),-float('inf'))
            approval_until=min(approval_until,metric_until)
            if approval_until<=checked_at:
                return observed('metric_result_expired')
        req=SlowRequest(f'{plan.plan_id}-forward-check',plan,checked_at,approval_until,sim_s,version)
        result=SlowResult(req.request_id,plan.snapshot_id,plan.plan_id,plan.candidates_hash,req.model_version,
                          RiskStatus.VETO,(first,),rationale,preferred_candidate_id=preference)
        applied=arb.decide(plan,ready.motion,now_monotonic_s=checked_at,now_sim_s=sim_s,request=req,result=result,
                           received_at_monotonic_s=checked_at)
        finished_at=finite_real(clock(),'arbitration completed time')
        if finished_at<checked_at:
            return observed('invalid_forecast_clock')
        if finished_at>=req.deadline_monotonic_s:
            return observed('expired_during_arbitration')
        if lease is not None and (rejected:=lease.check(finished_at,lead,lead_limit)):
            return observed(rejected)
        if not applied.slow.used:
            return observed('rejected_fresh_nomination')
        return observed('applied_fresh_forecast',applied)

    if occlusion:
        _same_capture(ready.current,occlusion_capture)
        if not same_wire_rgb(ready.current,occlusion_capture):
            return AdviceReview('unbound_shadow_pixels',fast,lead)
        if use_sparse_surface:
            line,status=_sparse_shadow_line(event,occlusion_capture)
        else:
            line,status=_forecast_shadow_line(event,ready.current,occlusion_capture)
        if line is None:
            return AdviceReview(status,fast,lead)
        check=review_shadow_choice(ready,line,first,valid,held_only=isinstance(event,SurfaceOcclusionForecast),
                                   ramped_stop=require_viable_stop)

        def observed_shadow(disposition,action=fast):
            return AdviceReview(disposition,action,lead,event.track.source_id,shadow=check)

        if check.preference is None:
            if require_viable_stop and check.baseline_margin_m is not None and check.baseline_margin_m<0.:
                checked=finite_real(clock(),'verified no-path monotonic time')
                if checked<now:
                    return observed_shadow('invalid_forecast_clock')
                if checked-sent>=max_age:
                    return observed_shadow('expired_wall_age')
                return AdviceReview('shadow_no_viable_path',fast,lead,event.track.source_id,shadow=check,
                                    no_path_until_monotonic_s=min(checked+.05,sent+max_age))
            return observed_shadow(check.disposition)
        version=('forward-surface-viability-lab-v1' if require_viable_stop else
                 SPARSE_SURFACE_MODEL_VERSION if use_sparse_surface else
                 (SURFACE_MODEL_VERSION if isinstance(event,SurfaceOcclusionForecast) else OCCLUSION_MODEL_VERSION))
        return nominate(check.preference,observed_shadow,version,
                        'Current stereo geometry confirms a side shadow and a smaller admissible approach step.')

    if use_conflict_zone:
        check=review_contact_zone(ready,event,first,valid,(lead,end-sim_s),camera_history,
                                  contact_margin=CONTACT_MARGIN_M,clearance=CLEARANCE_MARGIN_M)

        def observed_zone(disposition,action=fast):
            return AdviceReview(disposition,action,lead,check.actor_id,check.camera)

        if check.preference is None:
            return observed_zone(check.disposition)
        return nominate(check.preference,observed_zone,ZONE_MODEL_VERSION,
                        f'Fresh observations confirm a path conflict in the advised zone with {check.actor_id}.')

    if end-sim_s>plan.candidates[0].trajectory.times_s[-1]:
        return AdviceReview('risk_window_outside_fresh_horizon',fast,lead)
    boxes=ready.forecast.scene.boxes
    assumed=_in_current_ego(event,ready.current,sim_s-source_t)
    matches=tuple(a for a in boxes if assumed is not None and _metric_relationship(a,assumed) is not None
                  and abs(sin(a.yaw-assumed.yaw))<=.5)
    camera=metric=None
    added=()
    if not matches and camera_history:
        camera=reobserve_actor(event.source_region,event.source_capture_sha256,ready.current,
                               event.track.size_wlh,camera_history,boxes)
        matches=tuple(a for a in boxes if a.object_id==camera.actor_id)
        if not matches and metric_lease is not None:
            if (len(camera_history)<2 or
                    (camera_history[-2].content_sha256,camera_history[-1].content_sha256)!=
                    (metric_lease.previous_canonical_sha256,metric_lease.current_canonical_sha256)
                    or camera_history[-1].content_sha256!=ready.current.content_sha256):
                return AdviceReview('metric_history_mismatch',fast,lead,camera=camera)
            rejected=metric_lease.check(now,lead,lead_limit)
            if rejected:
                return AdviceReview(rejected,fast,lead,camera=camera)
            # Do not try another source to break a visibly ambiguous tie.
            if camera.status in ('competing_current_boxes','stationary_projection_not_ruled_out'):
                return AdviceReview('current_track_missing_or_ambiguous',fast,lead,camera=camera)
            metric=associate_metric_pair(metric_lease.pair,camera,camera_history,event.source_region.camera_name)
            if metric.actor is not None:
                candidate=metric.actor
                if any(not .65<=a/b<=1.55 for a,b in zip(candidate.size_wlh,event.track.size_wlh,strict=True)):
                    return AdviceReview('metric_actor_shape_disagrees',fast,lead,camera=camera,metric=metric)
                root='local-metric+'+candidate.object_id
                anchor=replace(candidate,object_id=root)
                still=replace(anchor,object_id=root+'+stationary',velocity_xy=(0.,0.))
                added=(anchor,still)
                if {b.object_id for b in boxes}&{a.object_id for a in added}:
                    raise ValueError('Independent metric proposal identities collide with Fast')
                matches=(anchor,)
                boxes+=added
    if len(matches)!=1:
        return AdviceReview('current_track_missing_or_ambiguous',fast,lead,camera=camera,metric=metric)
    match,=matches

    def observed(disposition,action=fast):
        return AdviceReview(disposition,action,lead,match.object_id,camera,metric)

    if not _visible_height(match) or localized_region(match,ready.current) is None:
        return observed('no_current_actor_pixels')

    contacts=measure_timed_contacts(plan,boxes)
    pending=frozenset(unresolved_anchor_boxes(contacts,boxes,ready.current))
    supporting=(match.object_id,) if not added else tuple(a.object_id for a in added)
    if pending.intersection(supporting):
        return observed('unlocalized_current_overlap')
    indices=[contacts.actor_ids.index(name) for name in supporting]
    times=np.array(contacts.times_s)
    in_window=(times>=lead)&(times<=end-sim_s)
    original=contacts.gaps[contacts.candidate_ids.index(first),indices]
    # The independent velocity is one hypothesis; do not rely on it if the
    # directly observed region is also compatible with a stationary actor.
    risky=in_window & (original<=-CONTACT_MARGIN_M).all(axis=0)
    if camera is None:
        # The metric-only path must agree not only now, but at the future event.
        dx,dy,vx,vy,_,tolerance=_metric_relationship(match,assumed)
        same_event=np.hypot(dx+vx*times,dy+vy*times)<=tolerance
        confirmed=(risky & same_event).any()
    else:
        # Same pixels across the recorded exposures; use fresh measured geometry.
        confirmed=risky.any()
    if not confirmed:
        return observed('forecast_risk_not_confirmed_on_current_plan')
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
                or (camera is not None and road_alt.unknown_samples>road_first.unknown_samples)
                or (road_alt.first_offroad_s is not None and
                    (road_first.first_offroad_s is None or road_alt.first_offroad_s<road_first.first_offroad_s))):
            continue
        alt_frame=contacts.gaps[contacts.candidate_ids.index(candidate_id)]
        if (alt_frame[indices][:,risky]<CLEARANCE_MARGIN_M).any() or (alt_frame[:,in_window]<=0.).any():
            continue
        if added and (alt_frame[indices][:,1:]<=0.).any():
            # A promised repair cannot just postpone this actor's measured
            # conflict to another representable instant of the fresh plan.
            continue
        pair=contacts.compare(first,candidate_id,frozenset(supporting),unlocalized_at_anchor=pending)
        if pair.introduced or pair.prolonged_initial_contact or pair.deepened_contact or pair.unresolved_initial_contact:
            continue
        risk=contacts.residual_risk(candidate_id,frozenset(contacts.actor_ids),pending)
        if best_risk is None or risk<best_risk:
            best_risk,new_choice=risk,candidate_id
    if new_choice is None:
        return observed('no_supported_fresh_change')

    version=METRIC_MODEL_VERSION if added else FORWARD_MODEL_VERSION
    return nominate(new_choice,observed,version,f'Current observation confirms the scheduled risk for {match.object_id}.',
                    lease=metric_lease if added else None)


def _forecast_shadow_line(event, low, high):
    if isinstance(event,SurfaceOcclusionForecast):
        screens=tuple(v for v in observe_screens(high,world_anchor=event.world_anchor) if np.all(
            np.abs(np.asarray(v.center_in_world(high))-event.world_anchor)<=(.60,.55,.48)))
        if len(screens)!=1 or not comparable_screen_shape(event.source_screen,screens[0]):
            return None,'fresh_surface_missing_or_ambiguous'
        line=shadow_line_from_surface(high,screens[0])
        return line,'side_shadow_not_confirmed'
    occluder=_in_current_ego(event,low,0.)
    if occluder is None:
        return None,'shadow_outside_current_metric_envelope'
    observed=inspect_shadow(high,occluder)
    if observed.evidence is None:
        return None,observed.disposition
    if not consistent_rear(event.source_surfaces,observed.evidence.surfaces):
        return None,'shadow_source_range_changed'
    return observed.evidence.guard_line_x_m,'confirmed'


def _sparse_shadow_line(event, high):
    from hybrid_drive.experiments.sparse_screen_recheck import recheck_sparse_screen

    result=recheck_sparse_screen(high,event.source_screen,event.world_anchor,source_rig_id=event.rig_id)
    line=shadow_line_from_surface(high,result.screen) if result.screen is not None else None
    return line,('side_shadow_not_confirmed' if result.screen is not None else f'sparse_{result.disposition}')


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
