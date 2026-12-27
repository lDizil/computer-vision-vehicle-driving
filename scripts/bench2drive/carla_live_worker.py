"""Local stdio worker for the Bench2Drive simulator seam; no CARLA client."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import importlib
import json
from math import isfinite
from numbers import Real
import os
from re import fullmatch
import sys
from time import monotonic, sleep

from carla_wire import MAX_STUDY_WAIT_S, LOCAL_CAMERA_PROFILES, OVERLAP_LAB_PROFILES, RawObservation, ReviewPoll, lease_reply, read_observation, read_study_request, stop_reply, write_reply


_IDENTIFIER = r'[A-Za-z_][A-Za-z0-9_]*'
_FACTORY_REFERENCE = _IDENTIFIER + r'(?:\.' + _IDENTIFIER + r')*:' + _IDENTIFIER
_MAX_LOCAL_FRAME_S = 30.
_MAX_PAUSED_WAIT_S = 8.
_POLL_S = .002
_SHADOW_MODES = {'forward-shadow-lab':'box', 'forward-surface-lab':'surface',
                 'forward-surface-viability-lab':'surface-viable','forward-surface-sparse-lab':'surface-sparse'}
_FORWARD_MODES = ('forward', 'forward-zone', *_SHADOW_MODES)
SLOW_MODES = ('fast', 'timed', *_FORWARD_MODES)
_FORWARD_MAX_BUDGET = 1.
_FORWARD_MAX_AGE = 6.
_REACTION_LEAD = .5
_STUDY_MODES = ('A','B','C','D')


def load_object_time(factory_reference):
    """The launcher chooses trusted local code. A packet never chooses a backend."""
    if (type(factory_reference) is not str or len(factory_reference)>256
            or not fullmatch(_FACTORY_REFERENCE,factory_reference)):
        raise ValueError('Expected one explicit local module:factory')
    module, name = factory_reference.split(':')
    factory = getattr(importlib.import_module(module),name,None)
    if not callable(factory):
        raise TypeError('The selected factory must be callable without arguments')
    return _object_time(factory())


def _object_time(backend):
    from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid

    if not isinstance(backend,ObjectTimeHybrid):
        raise TypeError('The factory must return an ObjectTimeHybrid instance')
    return backend


class BenchFrameWorker:
    """Serve exactly one stamped command/stop for each successfully decoded packet.

    No host-side deadline is carried on this wire. The local admission budget
    starts after packet decoding; the parent's FrameSupervisor remains the
    authority for transport, processing and the actual arrival time.
    """

    def __init__(self, backend, *, session, rear_axle_in_actor_ue_m, pinhole_verified,
                 limits, reply_budget_s, slow_budget_s, same_frame_wait_s=0.,
                 paused_simulator=False, steering_profile=None, slow_mode='timed',
                 camera_profile='stock', stereo_restart=False, surface_lab_delivery_lag_s=0.,
                 limit_slow_forward_effort=False, study_mode=None, study_audit_frame=None,
                 study_capture_bank=False, study_review_poll=False, longitudinal_profile=None,
                 clear_history_on_gap=False, study_threshold=.35):
        from carla_adapter import SensorHistory
        from carla_steering import SimulatorLongitudinalProfile, SimulatorSteeringProfile
        from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
        from hybrid_drive.experiments.live_forward_session import LiveForwardSession
        from hybrid_drive.experiments.live_timed_session import LiveObjectTimeSession
        from hybrid_drive.safety.arbiter import SafetyArbiter
        from hybrid_drive.safety.kinematics import KinematicLimits

        if not isinstance(limits,KinematicLimits):
            raise TypeError('Expected the trusted controller kinematic limits')
        if steering_profile is not None and not isinstance(steering_profile,SimulatorSteeringProfile):
            raise TypeError('Steering requires an explicit calibrated simulator profile')
        if longitudinal_profile is not None and not isinstance(longitudinal_profile,SimulatorLongitudinalProfile):
            raise TypeError('Longitudinal control requires an explicit measured simulator profile')
        self._longitudinal = longitudinal_profile
        self._reply_budget = _seconds(reply_budget_s,'reply budget',_MAX_LOCAL_FRAME_S)
        self._slow_budget = _seconds(slow_budget_s,'Slow budget',_MAX_LOCAL_FRAME_S)
        if min(self._reply_budget,self._slow_budget)<=0.:
            raise ValueError('Frame and Slow budgets must be positive')
        wait_limit = MAX_STUDY_WAIT_S if study_mode in _STUDY_MODES else _MAX_PAUSED_WAIT_S
        self._wait = _seconds(same_frame_wait_s,'same-frame wait',wait_limit)
        if type(paused_simulator) is not bool or (self._wait and not paused_simulator):
            raise ValueError('Waiting for Slow requires explicitly paused simulator time')
        if self._wait>min(self._reply_budget,self._slow_budget):
            raise ValueError('Same-frame wait is limited by the local frame and Slow budgets')
        if (type(stereo_restart) is not bool
                or (stereo_restart and (slow_mode!='timed' or not self._wait))):
            raise ValueError('Stereo restart requires a verified synchronous current-frame diagnostic')
        if (study_mode is not None and (study_mode not in _STUDY_MODES or slow_mode!='timed' or
                stereo_restart or limit_slow_forward_effort or camera_profile!='stock')):
            raise ValueError('Study mode uses the stock rig and no laboratory overrides')
        if slow_mode not in SLOW_MODES or (slow_mode!='timed' and (self._wait or paused_simulator)):
            raise ValueError('Only the timed mode may use same-frame waits')
        if type(limit_slow_forward_effort) is not bool or (limit_slow_forward_effort and
                (slow_mode!='timed' or not self._wait or steering_profile is not None or stereo_restart)):
            raise ValueError('Effort guard requires straight, held, current-frame timed review without restart')
        lag = _seconds(surface_lab_delivery_lag_s,'laboratory advice delivery lag',_FORWARD_MAX_AGE)
        if lag and _SHADOW_MODES.get(slow_mode) not in ('surface','surface-viable','surface-sparse'):
            raise ValueError('A capture-domain delay is only supported by the surface laboratory')
        if slow_mode in _FORWARD_MODES and (self._reply_budget>_FORWARD_MAX_BUDGET or self._slow_budget>_FORWARD_MAX_AGE):
            raise ValueError('Forward mode needs a bounded frame deadline (up to 1s) and forecast age (up to 6s)')
        if slow_mode in _SHADOW_MODES and (camera_profile not in ('near_stereo',*OVERLAP_LAB_PROFILES) or steering_profile is not None):
            raise ValueError('Shadow lab requires the straight, calibrated near-stereo prototype')
        if camera_profile in OVERLAP_LAB_PROFILES and (slow_mode not in ('fast','forward-surface-lab')
                                                     or steering_profile is not None):
            raise ValueError('Reframed optics are for the straight local comparisons only')
        self._limits, self._steering = limits, steering_profile
        self._limit_slow_effort = limit_slow_forward_effort
        self._mode, self._backend = slow_mode, _object_time(backend)
        self._history = SensorHistory(session=session,rear_axle_in_actor_ue_m=rear_axle_in_actor_ue_m,
                                      pinhole_verified=pinhole_verified,camera_profile=camera_profile,
                                      clear_on_gap=clear_history_on_gap)
        self._arbiter = SafetyArbiter(_LIMITS,_BRAKING)
        self._study = study_mode
        if (type(study_capture_bank) is not bool or type(study_review_poll) is not bool
                or (study_capture_bank and study_mode is None)
                or (study_review_poll and (study_mode not in ('C','D') or self._wait or paused_simulator))):
            raise ValueError('Study polls require a nonblocking C/D profile; capture logging requires a study mode')
        self._capture_bank = study_capture_bank
        self._review_poll = study_review_poll
        self._review_frame = None
        self.last_review_trace = None
        if study_audit_frame is not None and (study_mode!='A' or type(study_audit_frame) is not int or study_audit_frame<0):
            raise ValueError('Input audit is a separate Fast-only offline diagnostic')
        self._audit_frame = study_audit_frame
        if study_mode is not None:
            from study.policy import StudyPolicy

            self._session = StudyPolicy(self._backend, study_mode, self._slow_budget,
                                        steering_profile=self._steering, longitudinal_profile=self._longitudinal,
                                        occlusion_threshold=study_threshold)
        elif slow_mode=='timed':
            self._session = LiveObjectTimeSession(self._backend,slow_budget_s=self._slow_budget,clock=monotonic,
                                                   stereo_restart=stereo_restart)
        elif slow_mode in _FORWARD_MODES:
            # The parent promises no more than this total wall budget after
            # capture. Reserve all of it in addition to the useful lead.
            self._session = LiveForwardSession(self._backend,epoch_id=session,max_wall_age_s=self._slow_budget,
                                               minimum_lead_s=_REACTION_LEAD+self._reply_budget,
                                               enable_camera_reobservation=slow_mode=='forward',
                                               use_conflict_zone=slow_mode=='forward-zone',
                                               shadow_mode=_SHADOW_MODES.get(slow_mode),
                                               surface_lab_delivery_lag_s=lag)
        else:
            self._session = None
        self._closed = False
        self.last_frame_trace = None

    def handle(self, packet):

        if self._closed:
            raise RuntimeError('The frame worker has been closed')
        if not isinstance(packet,RawObservation):
            raise TypeError('Expected a complete verified camera packet')
        opened = monotonic()
        if self._review_poll:
            self._review_frame = None
            self._session.invalidate_review()
        summary = {'mode': self._mode, 'session':packet.stamp.session, 'frame':packet.stamp.frame,
                   'sim_us':packet.stamp.sim_us, 'source_sha256':packet.sha256, 'worker_received_s':opened}
        if self._study is not None:
            summary.update(study_mode=self._study, route_intent=asdict(packet.route_intent) if packet.route_intent else None)
        reply = self._handle(packet,opened,summary)
        self.last_frame_trace = summary | {'status':reply.status,'control':reply.control,
                                           'worker_wall_s':monotonic()-opened}
        return reply

    def _handle(self,packet,opened,summary):
        from carla_adapter import nonexpanding_slow_control

        deadline = opened+self._reply_budget
        stamp, digest = packet.stamp, packet.sha256

        def stop(reason):
            if monotonic()>=deadline:
                reason='deadline_expired'
            return stop_reply(stamp,digest,reason)

        if packet.route_intent is not None and self._study is None:
            return stop('no_decision')
        try:
            pair = self._history.accept(packet)
        except ValueError:
            if self._mode in _FORWARD_MODES:
                self._session.discard()
            return stop('stale_frame')  # SensorHistory did not admit this capture.

        sim_s = stamp.sim_us/1e6
        current, previous = pair.current,pair.previous
        try:
            if previous is None or monotonic()>=deadline:
                if self._study is None and self._mode=='timed':
                    self._session.poll(now_sim_s=sim_s)
                elif self._mode in _FORWARD_MODES:
                    self._session.discard()
                summary['worker_status']='missing_history' if previous is None else 'frame_budget_exhausted'
                if previous is None and monotonic()<deadline:
                    self._backend.prime_sensor_history(current.low)
                return stop('no_decision')
            selected,fast = self._choose(previous,current,sim_s,deadline,summary,packet.route_intent)
            if self._review_poll and summary.get('trigger') == 'launched':
                self._review_frame = (current,opened,deadline,packet.route_intent is not None)
            if selected is None:
                return stop('stale_plan')
            def translate(choice):
                return self._translate(current,choice,opened,deadline,packet.route_intent is not None)

            expires=None
            chosen_id=None
            if selected.resume_status is not None:
                summary['resume_status']=selected.resume_status
                summary['resume_tiles']=selected.resume_tiles
            if selected.arbitration is None:
                summary['no_plan_reason']=selected.no_plan_reason
                if selected.no_plan_reason!='no_supported_path':
                    return stop('no_decision')
                reply=stop('inadmissible')
                expires=selected.certificate_deadline_monotonic_s
                if expires is None:
                    return stop('no_decision')
            else:
                reply=translate(selected)
                used=selected.arbitration.slow
                study_change = (self._study is not None and fast is not None and fast.arbitration is not None
                                and selected.arbitration.selection.candidate_id is not None
                                and selected.arbitration.selection.candidate_id != fast.arbitration.selection.candidate_id)
                if (study_change or
                    (self._mode in ('forward-zone',*_SHADOW_MODES) and used.used)) and reply.status in ('controller_scope','inadmissible'):
                    # The verified candidate can still be outside this controller's scope.
                    # Never turn a hypothesis into an unrequested full-brake command.
                    if self._study == 'B':
                        summary['retired_geometry'] = 'study_nomination_untranslatable'
                    else:
                        summary['retired_slow'] = ('study_nomination_untranslatable' if self._study is not None else
                                                   'zone_nomination_untranslatable' if self._mode=='forward-zone'
                                                   else 'shadow_nomination_untranslatable')
                    summary['retired_candidate_id'] = selected.arbitration.selection.candidate_id
                    summary['retired_control_status'] = reply.status
                    selected=fast
                    reply=translate(selected)
                    used=selected.arbitration.slow
                chosen_id=selected.arbitration.selection.candidate_id if reply.status=='candidate' else None
                summary['slow_disposition']=used.disposition.value
                if selected.resume_status=='restart_certified':
                    expires=selected.certificate_deadline_monotonic_s
                    if expires is None:
                        return stop('no_decision')
                elif used.used:
                    expires=used.request.deadline_monotonic_s

            if expires is not None:
                if selected.resume_status=='restart_certified':
                    # The normal Fast candidate is not an authorization to
                    # initiate motion from rest.
                    fallback,fallback_id,fallback_slow=stop('no_decision'),None,'not_applied'
                else:
                    if fast is None or fast.arbitration is None:
                        return stop('no_decision')
                    fallback=translate(fast)
                    if self._study in ('C','D'):
                        summary['fast_fallback_control'] = fallback.control
                        summary['fast_fallback_status'] = fallback.status
                    fallback_id=fast.arbitration.selection.candidate_id if fallback.status=='candidate' else None
                    fallback_slow=fast.arbitration.slow.disposition.value
                if monotonic()>=expires:
                    summary['retired_slow']='expired_before_worker_reply'
                    summary['slow_disposition']=fallback_slow
                    chosen_id,reply=fallback_id,fallback
                elif (self._limit_slow_effort and selected.arbitration is not None
                      and not nonexpanding_slow_control(reply,fallback)):
                    summary['effort_guard']={'reason':'independent_forward_clearance_not_established',
                                             'proposal_id':selected.arbitration.selection.candidate_id,
                                             'proposed_control':reply.control,'fast_control':fallback.control}
                    summary['slow_disposition']=fallback_slow
                    chosen_id,reply=fallback_id,fallback
                else:
                    reply=lease_reply(reply,fallback,expires_s=expires,allow_steering=self._steering is not None)
                    if reply.lease is not None:
                        summary['lease']={'expires_s':expires,'status':fallback.status,'control':fallback.control,
                                          'selected_id':fallback_id}
            summary['plan_sha256']=selected.plan.candidates_hash
            summary['selected_id']=chosen_id
        except Exception as exc:
            # A decoder-valid frame can safely get an attributable stop. No
            # old plan or exception value is serialized to the control stream.
            print('Frame worker refused a frame: '+type(exc).__name__,file=sys.stderr)
            return stop('no_decision')
        if monotonic()>=deadline:
            summary['selected_id']=None
            return stop('deadline_expired')
        return reply

    def _translate(self,current,choice,opened,deadline,route_guided):
        from carla_adapter import BoundDecision, translate_control

        return translate_control(current,choice.plan,BoundDecision.for_frame(current,choice.arbitration),
                                 opened_s=opened,now_s=monotonic(),deadline_s=deadline,limits=self._limits,
                                 steering_profile=self._steering,longitudinal_profile=self._longitudinal,
                                 allow_calibrated_zero_speed=self._study is not None and route_guided)

    def poll(self, poll):
        if not isinstance(poll,ReviewPoll) or not self._review_poll or self._closed:
            raise ValueError('Expected an explicit pending study review poll')
        summary = {'frame':poll.stamp.frame,'session':poll.stamp.session,'sim_us':poll.stamp.sim_us,
                   'source_sha256':poll.source_sha256,'study_mode':self._study,'poll_received_s':monotonic()}

        def finish(reply,status):
            self.last_review_trace = summary | {'review_status':status,'control':reply.control,'status':reply.status}
            return reply

        frame = self._review_frame
        if frame is None or (frame[0].stamp,frame[0].source_sha256)!=(poll.stamp,poll.source_sha256):
            return finish(stop_reply(poll.stamp,poll.source_sha256,'review_rejected'),'source_retired')
        current,opened,deadline,route_guided = frame
        choices,status = self._session.poll_review(summary)
        if choices is None:
            if status != 'review_pending':
                self._review_frame = None
            outcome = 'review_pending' if status == 'review_pending' else 'review_rejected'
            return finish(stop_reply(poll.stamp,poll.source_sha256,outcome),status)
        self._review_frame = None
        selected,fast = choices
        preferred = self._translate(current,selected,opened,deadline,route_guided)
        baseline = self._translate(current,fast,opened,deadline,route_guided)
        expires = selected.arbitration.slow.request.deadline_monotonic_s
        if (preferred.status!='candidate' or baseline.status!='candidate' or preferred.control==baseline.control
                or monotonic()>=expires):
            return finish(stop_reply(poll.stamp,poll.source_sha256,'review_rejected'),'untranslatable_or_expired')
        summary.update(fast_choice_id=fast.arbitration.selection.candidate_id,
                       selected_id=selected.arbitration.selection.candidate_id,expires_s=expires)
        return finish(lease_reply(preferred,baseline,expires_s=expires,allow_steering=self._steering is not None),
                      'authority_offered')

    def _choose(self,previous,current,sim_s,deadline,summary,route_intent=None):
        from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope
        from hybrid_drive.experiments.live_timed_session import LiveFrameDecision

        pair=(previous.low,current.low,previous.high,current.high)
        if self._study is not None:
            selected,fast = self._session.advance(pair,deadline=deadline,wait_s=self._wait,trace=summary,
                                                  route_intent=route_intent,input_audit=current.stamp.frame==self._audit_frame,
                                                  capture_bank=self._capture_bank,continuous=self._review_poll)
            summary['worker_status']=selected.worker_status
            return selected,fast
        if self._mode=='fast':
            try:
                ready=self._backend.prepare_fast(*pair[:2])
            except OutOfPlanningEnvelope:
                answer=LiveFrameDecision(None,None,'fast_only','outside_fast_envelope')
            else:
                verdict=self._arbiter.decide(ready.plan,ready.motion,now_monotonic_s=monotonic(),now_sim_s=sim_s)
                answer=LiveFrameDecision(ready.plan,verdict,'fast_only')
            summary['worker_status']=answer.worker_status
            return answer,answer
        if self._mode in _FORWARD_MODES:
            step=self._session.advance(*pair,epoch_id=current.stamp.session)
            summary['worker_status']=step.last_worker_status
            summary['forward_disposition']=step.advisory.disposition if step.advisory else None
            summary['worker_busy']=step.worker_busy
            if step.delivery is not None:
                summary['forecast_delivery']=asdict(step.delivery)
            if self._mode=='forward-zone' and step.advisory and step.advisory.camera:
                summary['zone_camera_status']=step.advisory.camera.status
            if self._mode in _SHADOW_MODES and step.advisory and step.advisory.shadow:
                summary['shadow']=asdict(step.advisory.shadow)
            no_path=step.no_path_until_monotonic_s
            return (LiveFrameDecision(step.plan,step.arbitration,step.last_worker_status,
                                      'no_supported_path' if no_path is not None else None,
                                      certificate_deadline_monotonic_s=no_path),
                    LiveFrameDecision(step.plan,step.fast_arbitration,'fast_fallback'))

        fast=self._session.advance(*pair)
        answer=self._current_decision(fast,sim_s,deadline)
        summary['worker_status']=answer.worker_status if answer else 'stale_plan'
        return answer,fast

    def _current_decision(self, instant, sim_s, deadline):
        from hybrid_drive.safety.arbiter import SlowDisposition

        if (not self._wait or instant.worker_status!='pending'
                or (instant.arbitration is None and instant.resume_status!='stereo_supported_await_independent')):
            return instant
        reserve = min(.005,self._reply_budget/10.)  # Leave a time slice for validating a Fast fallback.
        until = min(deadline-reserve,monotonic()+self._wait)
        plan = instant.plan
        while monotonic()<until:
            checked = self._session.poll(now_sim_s=sim_s)
            if (checked.plan is None or checked.plan.snapshot_id!=plan.snapshot_id
                    or checked.plan.candidates_hash!=plan.candidates_hash or checked.plan.t_ref_s!=sim_s):
                return None  # The observed epoch is no longer executable, not even its Fast plan.
            if monotonic()>=until:
                break
            if checked.resume_status=='restart_certified':
                return checked
            if instant.resume_status is not None and checked.worker_status!='pending':
                return checked
            if checked.no_plan_reason=='no_supported_path':
                return checked  # Produced by LiveObjectTimeSession only for a validated current certificate.
            if checked.arbitration is not None and checked.arbitration.slow.disposition is SlowDisposition.APPLIED:
                return checked
            if checked.worker_status!='pending' or (checked.arbitration is not None and
                    checked.arbitration.slow.disposition is SlowDisposition.DEADLINE_EXCEEDED):
                break
            remaining = until-monotonic()
            if remaining>0.:
                sleep(min(remaining,_POLL_S))
        return instant  # No timely supported change: independently validated Fast remains the applicable candidate.

    def _loaded_model_receipt(self):
        if self._study is not None:
            from native_worker_factory import loaded_attestation

            try:
                receipt = loaded_attestation()
            except RuntimeError:
                return  # A local typed test double may have no native receipt.
            sys.stderr.write('MV_LOADED_MODEL ' + json.dumps(receipt,sort_keys=True,allow_nan=False) + '\n')
            sys.stderr.flush()

    def close(self):
        if not self._closed:
            self._closed=True
            if self._session is not None:
                self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()


def serve(source, sink, worker, *, trace_frames=False):
    reader = read_study_request if worker._review_poll else read_observation
    while True:
        request = reader(source)
        if request is None:
            return
        poll = isinstance(request,ReviewPoll)
        reply = worker.poll(request) if poll else worker.handle(request)
        write_reply(sink,reply)
        sink.flush()
        if trace_frames:
            marker, record = ('MV_REVIEW_TRACE ',worker.last_review_trace) if poll else ('MV_FRAME_TRACE ',worker.last_frame_trace)
            sys.stderr.write(marker+json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
            sys.stderr.flush()


def _seconds(value, name, maximum):
    if (isinstance(value,bool) or not isinstance(value,Real) or not 0.<=value<=maximum or not isfinite(value)):
        raise ValueError(name+' is outside the configured profile')
    return float(value)


@contextmanager
def _wire_stdout():
    # Reserve the original stdout for the only binary writer, including when
    # imported native libraries log directly to file descriptor 1.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()),'wb',buffering=0) as sink:
        os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
        try:
            yield sink
        finally:
            sys.stdout.flush()
            os.dup2(sink.fileno(),sys.stdout.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factory',required=True)
    parser.add_argument('--session',required=True)
    parser.add_argument('--rear-axle-in-actor-ue-m',nargs=3,type=float,required=True,metavar=('X','Y','Z'))
    parser.add_argument('--pinhole-verified',action='store_true',required=True)
    parser.add_argument('--reply-budget-s',type=float,required=True)
    parser.add_argument('--slow-budget-s',type=float,required=True)
    parser.add_argument('--same-frame-wait-s',type=float,default=0.)
    parser.add_argument('--paused-simulator',action='store_true')
    parser.add_argument('--slow-mode',choices=SLOW_MODES,default='timed')
    parser.add_argument('--surface-lab-delivery-lag-s',type=float,default=0.,
                        help='hold a successful surface forecast until at least this capture-domain age')
    parser.add_argument('--camera-profile',choices=LOCAL_CAMERA_PROFILES,default='stock')
    parser.add_argument('--stereo-restart',action='store_true')
    parser.add_argument('--limit-slow-forward-effort',action='store_true')
    parser.add_argument('--trace-frames',action='store_true')
    parser.add_argument('--study-mode',choices=_STUDY_MODES)
    parser.add_argument('--study-seed',type=int,default=0)
    parser.add_argument('--study-threshold',type=float,choices=(.25,.35),default=.35)
    parser.add_argument('--study-audit-frame',type=int)
    parser.add_argument('--study-capture-bank',action='store_true')
    parser.add_argument('--study-review-poll',action='store_true')
    parser.add_argument('--steering-calibration',nargs=4,type=float,metavar=('WHEELBASE_M','MAX_RAD','MIN_MPS','MAX_MPS'))
    parser.add_argument('--steering-max-command', type=float)
    parser.add_argument('--longitudinal-calibration', type=json.loads)
    parser.add_argument('--clear-history-on-gap', action='store_true')
    args = parser.parse_args(argv)
    if args.steering_max_command is not None and args.steering_calibration is None:
        parser.error('A steering command limit requires a measured steering profile')
    if not 0 <= args.study_seed <= 2**32-1:
        parser.error('Invalid study seed')
    with _wire_stdout() as sink:
        if args.study_mode is not None:
            import random

            import numpy as np
            import torch

            random.seed(args.study_seed)
            np.random.seed(args.study_seed)
            torch.manual_seed(args.study_seed)
            print('MV_STUDY_SEED '+str(args.study_seed),file=sys.stderr,flush=True)
        from carla_steering import SimulatorLongitudinalProfile, SimulatorSteeringProfile
        from hybrid_drive.safety.kinematics import KinematicLimits

        steering = SimulatorSteeringProfile(*args.steering_calibration,
            max_command=1. if args.steering_max_command is None else args.steering_max_command
        ) if args.steering_calibration else None
        longitudinal = (SimulatorLongitudinalProfile(**args.longitudinal_calibration)
                        if args.longitudinal_calibration is not None else None)
        # This is the CLI controller envelope, rechecked after the model's
        # own arbiter. The caller-configurable Python API receives explicit limits.
        limits = KinematicLimits(.5,20.,8.,20.)
        with BenchFrameWorker(load_object_time(args.factory),session=args.session,
                rear_axle_in_actor_ue_m=tuple(args.rear_axle_in_actor_ue_m),pinhole_verified=args.pinhole_verified,
                limits=limits,reply_budget_s=args.reply_budget_s,slow_budget_s=args.slow_budget_s,
                same_frame_wait_s=args.same_frame_wait_s,paused_simulator=args.paused_simulator,
                steering_profile=steering,slow_mode=args.slow_mode,
                camera_profile=args.camera_profile,stereo_restart=args.stereo_restart,
                surface_lab_delivery_lag_s=args.surface_lab_delivery_lag_s,
                limit_slow_forward_effort=args.limit_slow_forward_effort,study_mode=args.study_mode,
                study_audit_frame=args.study_audit_frame,study_capture_bank=args.study_capture_bank,
                study_review_poll=args.study_review_poll,longitudinal_profile=longitudinal,
                clear_history_on_gap=args.clear_history_on_gap,study_threshold=args.study_threshold) as worker:
            worker._loaded_model_receipt()
            serve(sys.stdin.buffer,sink,worker,trace_frames=args.trace_frames)


if __name__=='__main__':
    main()
