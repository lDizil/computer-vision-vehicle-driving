"""Nonblocking Slow integration for an explicitly sampled simulator frame."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import monotonic

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope, _same_capture
from hybrid_drive.experiments.object_time_hybrid import TIMED_MODEL_VERSION, ObjectTimeHybrid, PreparedObjectTime
from hybrid_drive.experiments.stop_resume import ResumeNomination, probe_resume, same_wire_rgb
from hybrid_drive.safety.selection import DecisionStatus
from hybrid_drive.safety.arbiter import ArbitrationDecision, SafetyArbiter, SlowDisposition
from hybrid_drive.safety.timed_veto import TimedVetoAudit


@dataclass(frozen=True)
class LiveFrameDecision:
    plan: CandidateSet | None
    arbitration: ArbitrationDecision | None
    worker_status: str
    no_plan_reason: str | None = None
    certificate_deadline_monotonic_s: float | None = None
    resume_status: str | None = None
    resume_tiles: int = 0


@dataclass(frozen=True)
class _Completed:
    certificate: TimedVetoAudit
    received_at: float
    restart_check: str | None = None


class LiveObjectTimeSession:
    """One calling thread plus at most one independent Slow computation.

    Fast computation is synchronous; it never waits for a Slow future. If Slow
    is busy, the new frame does not queue more work. Photos at both resolutions
    must have common source provenance (e.g. SensorHistory's single RGB packet).
    No reply can be rebased to a different capture or carried past its wall-clock
    deadline. This is not a real-time throughput guarantee for model execution.
    """

    def __init__(self,model: ObjectTimeHybrid,*,slow_budget_s: float,clock: Callable[[],float]=monotonic,
                 stereo_restart: bool=False):
        self._budget=finite_real(slow_budget_s,'Slow wall-clock budget')
        if self._budget<=0.:
            raise ValueError('The Slow wall-clock budget must be positive')
        if type(stereo_restart) is not bool:
            raise ValueError('Stereo restart must be an explicit experiment mode')
        self._model=model
        self._stereo_restart=stereo_restart
        self._restart_hold=False
        self._restart_status=None
        self._nomination: ResumeNomination|None=None
        self._restart_tiles=0
        self._clock=clock
        self._arbiter=SafetyArbiter(_LIMITS,_BRAKING)
        self._worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mv-slow')
        self._flight: tuple[SlowRequest,Future[_Completed]]|None=None
        self._pending: SlowRequest|None=None
        self._arrived: _Completed|None=None
        self._prepared: PreparedObjectTime|None=None
        self._capture: CameraSnapshot|None=None
        self._latest_sim_s: float|None=None
        self._worker_status='not_requested'
        self._closed=False

    def advance(self,previous: CameraSnapshot,current: CameraSnapshot,
                previous_high: CameraSnapshot,current_high: CameraSnapshot) -> LiveFrameDecision:
        self._require_open()
        if self._capture is not None and (current.rig_id!=self._capture.rig_id
                or current.ref_time_us<=self._capture.ref_time_us or current.snapshot_id==self._capture.snapshot_id):
            raise ValueError('The current frame must advance the same capture session')
        stamp=current.ref_time_us/1e6
        if self._latest_sim_s is not None and stamp<self._latest_sim_s:
            raise ValueError('An observation cannot precede a reported simulator advance')
        self._latest_sim_s=stamp
        self._capture=current
        # A failed new Fast frame must not leave the old plan executable.
        self._prepared=self._pending=self._arrived=None
        self._restart_hold=False
        self._restart_status=self._nomination=None
        self._restart_tiles=0
        self._worker_status='not_requested'
        try:
            ready=self._model.prepare_fast(previous,current)
        except OutOfPlanningEnvelope:
            return LiveFrameDecision(None,None,self._worker_status,'outside_fast_envelope')
        if (ready.current.content_sha256!=current.content_sha256
                or (ready.plan.snapshot_id,ready.plan.t_ref_s)!=(current.snapshot_id,current.ref_time_us/1e6)):
            raise ValueError('Fast did not prepare a plan for the current capture')
        self._prepared=ready

        if self._stereo_restart and (current.motion is None or abs(current.motion.vx_mps)<=.06):
            self._restart_hold=True
            _same_capture(previous,previous_high)
            _same_capture(current,current_high)
            probe=probe_resume(ready,current_high,_LIMITS)
            if probe.nomination is not None and not (
                    same_wire_rgb(previous,previous_high) and same_wire_rgb(current,current_high)):
                self._restart_status='rgb_source_mismatch'
                return self._hold(ready,'restart_not_authorized',self._restart_status)
            self._restart_status,self._nomination=probe.status,probe.nomination
            self._restart_tiles=probe.tiles
            if probe.nomination is None:
                return self._hold(ready,'restart_not_authorized',probe.status)

        if self._flight is not None and self._flight[1].done():
            self._flight=None
        if self._flight is None:
            started=self._clock()
            req=SlowRequest(f'{ready.plan.plan_id}-live',ready.plan,started,started+self._budget,ready.plan.t_ref_s,
                            TIMED_MODEL_VERSION)
            self._pending=req
            launch=self._worker.submit(self._inspect,ready,previous_high,current_high,req,self._nomination)
            self._flight=(req,launch)
            self._worker_status='pending'
        else:
            self._worker_status='skipped_worker_busy'
        if self._restart_hold:
            return self._hold(ready,self._worker_status,self._restart_status)
        # This control call is Fast-only, even for an immediately ready worker.
        return LiveFrameDecision(ready.plan,self._arbiter.decide(ready.plan,ready.motion,now_monotonic_s=self._clock(),
                                 now_sim_s=ready.plan.t_ref_s),self._worker_status)

    def poll(self,*,now_sim_s: float) -> LiveFrameDecision:
        self._require_open()
        stamp=finite_real(now_sim_s,'Simulation time')
        if self._latest_sim_s is None or stamp>self._latest_sim_s:
            self._latest_sim_s=stamp
            self._prepared=self._pending=self._arrived=self._nomination=None
            self._restart_hold=False
            self._worker_status='retired_observation'
            return LiveFrameDecision(None,None,self._worker_status,'new_observation_required')
        if stamp<self._latest_sim_s:
            return LiveFrameDecision(None,None,self._worker_status,'stale_simulation_clock')
        if self._prepared is None:
            return LiveFrameDecision(None,None,self._worker_status,'no_current_fast_plan')
        ready=self._prepared
        self._collect_done()
        arrived=self._arrived
        checked=self._arbiter.decide(ready.plan,ready.motion,now_monotonic_s=self._clock(),now_sim_s=now_sim_s,
                request=self._pending,result=arrived.certificate.result if arrived else None,
                received_at_monotonic_s=arrived.received_at if arrived else None)
        if self._restart_hold:
            return self._resolve_restart(ready,arrived,checked)
        if (arrived is not None and arrived.certificate.disposition=='no_supported_path'
                and arrived.certificate.blocking_witnesses and checked.slow.disposition is SlowDisposition.UNKNOWN_RESULT):
            # UNKNOWN_RESULT is reached only after the arbiter has checked
            # freshness and reply identity. The absence is a separate outcome,
            # not a reason to drive the shape-valid Fast fallback candidate.
            return LiveFrameDecision(ready.plan,None,self._worker_status,'no_supported_path',
                                     self._pending.deadline_monotonic_s)
        return LiveFrameDecision(ready.plan,checked,self._worker_status)

    def _hold(self,ready,status,reason):
        return LiveFrameDecision(ready.plan,None,status,'hold_for_restart',resume_status=reason,
                                 resume_tiles=self._restart_tiles)

    def _resolve_restart(self,ready,arrived,checked):
        if arrived is None or self._nomination is None:
            reason='independent_worker_error' if self._worker_status=='worker_error' else self._restart_status
            return self._hold(ready,self._worker_status,reason)
        if arrived.restart_check!='independent_checked':
            return self._hold(ready,self._worker_status,arrived.restart_check)
        request=self._pending
        if (request is None or checked.decided_at_monotonic_s>=request.deadline_monotonic_s
                or checked.slow.disposition not in (SlowDisposition.APPLIED,SlowDisposition.UNKNOWN_RESULT)):
            return self._hold(ready,self._worker_status,'restart_confirmation_expired_or_invalid')
        if (checked.slow.disposition is not SlowDisposition.APPLIED
                or arrived.certificate.disposition!='no_switch'
                or arrived.certificate.result.status is not RiskStatus.NO_VETO):
            return self._hold(ready,self._worker_status,'restart_not_confirmed_by_veto')
        nominee=self._nomination
        if (nominee.snapshot_sha256,nominee.plan_sha256)!=(ready.current.content_sha256,ready.plan.candidates_hash):
            return self._hold(ready,self._worker_status,'restart_plan_mismatch')
        candidate=next(c for c in ready.plan.candidates if c.candidate_id==nominee.candidate_id)
        report=next(a for a in checked.selection.assessments if a.candidate_id==nominee.candidate_id)
        if report.vetoed or not report.report.within_limits:
            return self._hold(ready,self._worker_status,'restart_not_kinematically_admissible')
        selected=replace(checked.selection,status=DecisionStatus.CANDIDATE,candidate_id=candidate.candidate_id,
                         trajectory=candidate.trajectory,fallback=None)
        return LiveFrameDecision(ready.plan,replace(checked,selection=selected),self._worker_status,
                                 certificate_deadline_monotonic_s=request.deadline_monotonic_s,
                                 resume_status='restart_certified',resume_tiles=self._restart_tiles)

    def close(self):
        if not self._closed:
            self._closed=True
            self._prepared=self._pending=self._arrived=self._flight=None
            self._worker.shutdown(wait=False,cancel_futures=True)

    def _inspect(self,prepared,before,current,request,nomination):
        take=lambda:(before,current)
        if nomination is None:
            audit=self._model.inspect(prepared,take,request)
            check=None
        else:
            audit,check=self._model.inspect_resume(prepared,take,request,nomination)
        if not isinstance(audit,TimedVetoAudit):
            raise TypeError('Expected a typed geometry audit from the Slow worker')
        return _Completed(audit,self._clock(),check)

    def _collect_done(self):
        if self._flight is None or not self._flight[1].done():
            return
        request,work=self._flight
        self._flight=None
        if request is not self._pending:
            return
        try:
            self._arrived=work.result()
            self._worker_status='finished'
        except Exception:
            self._worker_status='worker_error'

    def _require_open(self):
        if self._closed:
            raise RuntimeError('The live session has been closed')
