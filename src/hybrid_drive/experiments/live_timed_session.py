"""Nonblocking Slow integration for an explicitly sampled simulator frame."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.contracts.slow import SlowRequest
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope
from hybrid_drive.experiments.object_time_hybrid import TIMED_MODEL_VERSION, ObjectTimeHybrid, PreparedObjectTime
from hybrid_drive.safety.arbiter import ArbitrationDecision, SafetyArbiter, SlowDisposition
from hybrid_drive.safety.timed_veto import TimedVetoAudit


@dataclass(frozen=True)
class LiveFrameDecision:
    plan: CandidateSet | None
    arbitration: ArbitrationDecision | None
    worker_status: str
    no_plan_reason: str | None = None
    certificate_deadline_monotonic_s: float | None = None


@dataclass(frozen=True)
class _Completed:
    certificate: TimedVetoAudit
    received_at: float


class LiveObjectTimeSession:
    """One calling thread plus at most one independent Slow computation.

    Fast computation is synchronous; it never waits for a Slow future. If Slow
    is busy, the new frame does not queue more work. Photos at both resolutions
    must have common source provenance (e.g. SensorHistory's single RGB packet).
    No reply can be rebased to a different capture or carried past its wall-clock
    deadline. This is not a real-time throughput guarantee for model execution.
    """

    def __init__(self,model: ObjectTimeHybrid,*,slow_budget_s: float,clock: Callable[[],float]=monotonic):
        self._budget=finite_real(slow_budget_s,'Slow wall-clock budget')
        if self._budget<=0.:
            raise ValueError('The Slow wall-clock budget must be positive')
        self._model=model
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
        self._worker_status='not_requested'
        try:
            ready=self._model.prepare_fast(previous,current)
        except OutOfPlanningEnvelope:
            return LiveFrameDecision(None,None,self._worker_status,'outside_fast_envelope')
        if (ready.plan.snapshot_id,ready.plan.t_ref_s)!=(current.snapshot_id,current.ref_time_us/1e6):
            raise ValueError('Fast did not prepare a plan for the current capture')
        self._prepared=ready

        if self._flight is not None and self._flight[1].done():
            self._flight=None
        if self._flight is None:
            started=self._clock()
            req=SlowRequest(f'{ready.plan.plan_id}-live',ready.plan,started,started+self._budget,ready.plan.t_ref_s,
                            TIMED_MODEL_VERSION)
            self._pending=req
            launch=self._worker.submit(self._inspect,ready,previous_high,current_high,req)
            self._flight=(req,launch)
            self._worker_status='pending'
        else:
            self._worker_status='skipped_worker_busy'
        # This control call is Fast-only, even for an immediately ready worker.
        return LiveFrameDecision(ready.plan,self._arbiter.decide(ready.plan,ready.motion,now_monotonic_s=self._clock(),
                                 now_sim_s=ready.plan.t_ref_s),self._worker_status)

    def poll(self,*,now_sim_s: float) -> LiveFrameDecision:
        self._require_open()
        stamp=finite_real(now_sim_s,'Simulation time')
        if self._latest_sim_s is None or stamp>self._latest_sim_s:
            self._latest_sim_s=stamp
            self._prepared=self._pending=self._arrived=None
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
        if (arrived is not None and arrived.certificate.disposition=='no_supported_path'
                and arrived.certificate.blocking_witnesses and checked.slow.disposition is SlowDisposition.UNKNOWN_RESULT):
            # UNKNOWN_RESULT is reached only after the arbiter has checked
            # freshness and reply identity. The absence is a separate outcome,
            # not a reason to drive the shape-valid Fast fallback candidate.
            return LiveFrameDecision(ready.plan,None,self._worker_status,'no_supported_path',
                                     self._pending.deadline_monotonic_s)
        return LiveFrameDecision(ready.plan,checked,self._worker_status)

    def close(self):
        if not self._closed:
            self._closed=True
            self._prepared=self._pending=self._arrived=self._flight=None
            self._worker.shutdown(wait=False,cancel_futures=True)

    def _inspect(self,prepared,before,current,request):
        audit=self._model.inspect(prepared,lambda:(before,current),request)
        if not isinstance(audit,TimedVetoAudit):
            raise TypeError('Expected a typed geometry audit from the Slow worker')
        return _Completed(audit,self._clock())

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
