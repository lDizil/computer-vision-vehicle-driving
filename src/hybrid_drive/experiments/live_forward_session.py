"""One distant Slow query in flight, with independent per-capture Fast decisions."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future,ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import monotonic

from hybrid_drive.contracts._validation import finite_real, identifier
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.experiments.forward_advisory import AdviceReview,PublishedForecast,review_forecast
from hybrid_drive.experiments.forward_risk import ForecastComputation,ForwardRiskEstimator
from hybrid_drive.experiments.hybrid_replay import _BRAKING,_LIMITS
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope
from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid,PreparedObjectTime
from hybrid_drive.experiments.occlusion_risk import OcclusionRiskEstimator
from hybrid_drive.safety.arbiter import ArbitrationDecision,SafetyArbiter


@dataclass(frozen=True)
class ForecastDelivery:
    source_t_s: float
    source_plan_sha256: str
    review_t_s: float
    result: str
    capture_to_completion_wall_s: float
    capture_to_review_wall_s: float
    risk_start_s: float | None = None
    risk_end_s: float | None = None


@dataclass(frozen=True)
class ForwardFrameDecision:
    plan: CandidateSet | None
    arbitration: ArbitrationDecision | None
    advisory: AdviceReview | None
    last_worker_status: str
    worker_busy: bool
    fast_arbitration: ArbitrationDecision | None = None
    no_path_until_monotonic_s: float | None = None
    delivery: ForecastDelivery | None = None


@dataclass(frozen=True)
class _Flight:
    work: Future
    source: PreparedObjectTime
    submitted_at: float
    independent_capture_sha256: str
    revoked: bool = False


class LiveForwardSession:
    """No result from this worker can be executed as the old plan's answer.

    The caller owns a single recording or simulator epoch. Both resolutions
    must derive from the same raw observations, just as in live_timed_session.
    Fast computation is synchronous; it never joins a running Slow worker.
    """

    def __init__(self,model: ObjectTimeHybrid,*,epoch_id: str,max_wall_age_s: float=6.,
                 clock: Callable[[],float]=monotonic,enable_camera_reobservation: bool=False,
                 minimum_lead_s: float=.5,use_conflict_zone: bool=False,shadow_mode: str | None=None,
                 surface_lab_delivery_lag_s: float=0.):
        age=finite_real(max_wall_age_s,'maximum forecast age')
        lead=finite_real(minimum_lead_s,'minimum useful lead')
        lag=finite_real(surface_lab_delivery_lag_s,'laboratory advice delivery lag')
        if age<=0. or lead<=0.:
            raise ValueError('Forecast age and minimum lead must be positive')
        surface_modes=('surface','surface-viable','surface-sparse')
        if not 0.<=lag<=6. or (lag and shadow_mode not in surface_modes):
            raise ValueError('A capture-domain delay is only supported by the surface laboratory')
        if (any(type(flag) is not bool for flag in (enable_camera_reobservation,use_conflict_zone))
                or shadow_mode not in (None,'box',*surface_modes)
                or (shadow_mode is not None and (use_conflict_zone or enable_camera_reobservation))):
            raise ValueError('Select one explicitly enabled forecast confirmation strategy')
        self._model=model
        self._epoch=identifier(epoch_id,'capture epoch')
        self._estimator=(ForwardRiskEstimator(model) if shadow_mode is None else
                         OcclusionRiskEstimator(model,measured_surface=shadow_mode in surface_modes))
        self._age=age
        self._lead=lead
        self._delivery_lag=lag
        self._use_conflict_zone=use_conflict_zone
        self._use_occlusion=shadow_mode is not None
        self._require_viable_stop=shadow_mode=='surface-viable'
        self._use_sparse_surface=shadow_mode=='surface-sparse'
        self._clock=clock
        self._arbiter=SafetyArbiter(_LIMITS,_BRAKING)
        self._worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mv-forward')
        self._flight: _Flight|None=None
        self._publication: PublishedForecast|None=None
        self._capture: CameraSnapshot|None=None
        self._status='not_requested'
        self._closed=False
        self._views=deque(maxlen=23) if enable_camera_reobservation or use_conflict_zone else None

    def advance(self,previous,current,previous_high,current_high,*,epoch_id: str) -> ForwardFrameDecision:
        if self._closed:
            raise RuntimeError('The forward session is closed')
        if epoch_id!=self._epoch:
            self._revoke_advice()
            raise ValueError('A forward session cannot mix capture epochs')
        if self._capture is not None and (current.rig_id!=self._capture.rig_id
                or current.ref_time_us<=self._capture.ref_time_us or current.snapshot_id==self._capture.snapshot_id):
            self._revoke_advice()
            raise ValueError('A forward session only accepts newer frames of the same rig')
        self._capture=current
        ingress=finite_real(self._clock(),'frame ingress time')
        try:
            ready=self._model.prepare_fast(previous,current)
        except OutOfPlanningEnvelope:
            self._revoke_advice()
            return ForwardFrameDecision(None,None,None,'outside_fast_envelope',self._flight is not None)
        except Exception:
            self._revoke_advice()
            raise
        if (ready.current.content_sha256!=current.content_sha256
                or (ready.plan.snapshot_id,ready.plan.t_ref_s)!=(current.snapshot_id,current.ref_time_us/1e6)):
            self._revoke_advice()
            raise ValueError('Fast provided a plan for another frame')
        self._remember(current)
        delivery=self._take_finished(ready.plan.t_ref_s)
        now=self._clock()
        check=None
        if self._publication is not None:
            check=review_forecast(ready,self._publication,epoch_id=self._epoch,clock=self._clock,max_wall_age_s=self._age,
                                  minimum_lead_s=self._lead,camera_history=self._observations(current),
                                  use_conflict_zone=self._use_conflict_zone,
                                  occlusion_capture=current_high if self._use_occlusion else None,
                                  require_viable_stop=self._require_viable_stop,
                                  use_sparse_surface=self._use_sparse_surface)
            if check.disposition in ('expired_wall_age','risk_window_too_late','invalid_forecast_clock',
                                     'expired_during_arbitration','shadow_boundary_no_longer_ahead'):
                self._publication=None
        # Keep the identical current Fast decision for the transport to fall
        # back to if the locally approved advisory expires during translation.
        fast=(check.arbitration if check is not None and not check.arbitration.slow.used else
              self._arbiter.decide(ready.plan,ready.motion,now_monotonic_s=now,now_sim_s=ready.plan.t_ref_s))
        result=check.arbitration if check is not None else fast
        if self._flight is None and self._publication is None:
            self._remember(current,force=True)
            work=self._worker.submit(self._inspect,ready,previous_high,current_high)
            self._flight=_Flight(work,ready,ingress,current_high.content_sha256)
        no_path=check.no_path_until_monotonic_s if check is not None else None
        return ForwardFrameDecision(ready.plan,result if no_path is None else None,check,
                                    self._status,self._flight is not None,fast,no_path,delivery)

    def discard(self):
        """Revoke advice from before a known missing or invalid observation."""
        if self._closed:
            raise RuntimeError('The forward session is closed')
        self._revoke_advice()
        self._status='retired_observation'

    def close(self):
        if not self._closed:
            self._closed=True
            self._revoke_advice()
            self._flight=None
            self._worker.shutdown(wait=False,cancel_futures=True)

    def _observations(self,current):
        if not self._views:
            return ()
        history=tuple(self._views)
        return history if history[-1].content_sha256==current.content_sha256 else (*history,current)

    def _remember(self,current,*,force=False):
        if self._views is None or any(v.calibration.width*v.calibration.height>512_000 for v in current.views):
            return
        if not self._views:
            self._views.append(current)
            return
        dt=current.ref_time_us-self._views[-1].ref_time_us
        if dt>=250_000 or (force and dt>0):
            self._views.append(current)

    def _revoke_advice(self):
        self._publication=None
        if self._views is not None:
            self._views.clear()
        if self._flight is not None:
            self._flight=replace(self._flight,revoked=True)

    def _inspect(self,source,previous,current):
        computed=self._estimator.inspect(source,previous,current)
        return computed,self._clock()

    def _take_finished(self,review_t_s):
        flight=self._flight
        if flight is None or not flight.work.done():
            return None
        self._flight=None
        if flight.revoked:
            self._status='revoked_capture'
            return None
        try:
            result,received=flight.work.result()
            if not isinstance(result,ForecastComputation):
                raise TypeError('Expected a typed forecast computation')
            event=result.event
            received=finite_real(received,'forecast receipt')
            if not flight.submitted_at<=received<=flight.submitted_at+self._age:
                self._status='worker_expired'
                return None
            now=finite_real(self._clock(),'forecast delivery time')
            if now<received or now-flight.submitted_at>=self._age:
                self._status='worker_expired'
                return None
            ready=flight.source
            delivery=ForecastDelivery(ready.plan.t_ref_s,ready.plan.candidates_hash,review_t_s,result.disposition,
                received-flight.submitted_at,now-flight.submitted_at,
                event.risk_start_s if event else None,event.risk_end_s if event else None)
            self._status=result.disposition
            if event is None:
                return delivery  # No Slow recommendation to delay in the negative-control case.
            if ((event.source_plan_sha256,event.source_capture_sha256,event.source_t_s,event.rig_id,
                 event.independent_capture_sha256)!=
                    (ready.plan.candidates_hash,ready.current.content_sha256,ready.plan.t_ref_s,ready.current.rig_id,
                     flight.independent_capture_sha256)):
                self._status='wrong_forecast_anchor'
                return None
            if review_t_s<event.source_t_s+self._delivery_lag:
                self._flight=flight
                self._status='awaiting_capture_delivery'
                return None
            self._publication=PublishedForecast(event,self._epoch,flight.submitted_at,received)
            return delivery
        except Exception:
            self._status='worker_error'
            return None
