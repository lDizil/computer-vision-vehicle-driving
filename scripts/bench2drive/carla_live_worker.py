"""Local stdio worker for the Bench2Drive simulator seam; no CARLA client."""

import argparse
from contextlib import contextmanager
import importlib
from math import isfinite
from numbers import Real
import os
from re import fullmatch
import sys
from time import monotonic, sleep

from carla_wire import RawObservation, read_observation, stop_reply, write_reply


_IDENTIFIER = r'[A-Za-z_][A-Za-z0-9_]*'
_FACTORY_REFERENCE = _IDENTIFIER + r'(?:\.' + _IDENTIFIER + r')*:' + _IDENTIFIER
_MAX_LOCAL_FRAME_S = 30.
_MAX_PAUSED_WAIT_S = 8.
_POLL_S = .002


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
                 paused_simulator=False, steering_profile=None):
        from carla_adapter import SensorHistory
        from carla_steering import SimulatorSteeringProfile
        from hybrid_drive.experiments.live_timed_session import LiveObjectTimeSession
        from hybrid_drive.safety.kinematics import KinematicLimits

        if not isinstance(limits,KinematicLimits):
            raise TypeError('Expected the trusted controller kinematic limits')
        if steering_profile is not None and not isinstance(steering_profile,SimulatorSteeringProfile):
            raise TypeError('Steering requires an explicit calibrated simulator profile')
        self._reply_budget = _seconds(reply_budget_s,'reply budget',_MAX_LOCAL_FRAME_S)
        self._slow_budget = _seconds(slow_budget_s,'Slow budget',_MAX_LOCAL_FRAME_S)
        if min(self._reply_budget,self._slow_budget)<=0.:
            raise ValueError('Frame and Slow budgets must be positive')
        self._wait = _seconds(same_frame_wait_s,'same-frame wait',_MAX_PAUSED_WAIT_S)
        if type(paused_simulator) is not bool or (self._wait and not paused_simulator):
            raise ValueError('Waiting for Slow requires explicitly paused simulator time')
        if self._wait>min(self._reply_budget,self._slow_budget):
            raise ValueError('Same-frame wait is limited by the local frame and Slow budgets')
        self._limits, self._steering = limits, steering_profile
        self._history = SensorHistory(session=session,rear_axle_in_actor_ue_m=rear_axle_in_actor_ue_m,
                                      pinhole_verified=pinhole_verified)
        self._session = LiveObjectTimeSession(_object_time(backend),slow_budget_s=self._slow_budget,clock=monotonic)
        self._closed = False

    def handle(self, packet):
        from carla_adapter import BoundDecision, translate_control

        if self._closed:
            raise RuntimeError('The frame worker has been closed')
        if not isinstance(packet,RawObservation):
            raise TypeError('Expected a complete verified camera packet')
        opened = monotonic()
        deadline = opened+self._reply_budget
        stamp, digest = packet.stamp, packet.sha256

        def stop(reason):
            if monotonic()>=deadline:
                reason='deadline_expired'
            return stop_reply(stamp,digest,reason)

        try:
            pair = self._history.accept(packet)
        except ValueError:
            return stop('stale_frame')  # SensorHistory did not admit this capture.

        sim_s = stamp.sim_us/1e6
        current, previous = pair.current,pair.previous
        try:
            if previous is None or monotonic()>=deadline:
                self._session.poll(now_sim_s=sim_s)  # Revoke any previously used epoch even during warmup.
                return stop('no_decision')
            instant = self._session.advance(previous.low,current.low,previous.high,current.high)
            selected = self._current_decision(instant,sim_s,deadline)
            if selected is None:
                return stop('stale_plan')
            if selected.arbitration is None:
                return stop('inadmissible' if selected.no_plan_reason=='no_supported_path' else 'no_decision')
            now = monotonic()
            if now>=deadline:
                return stop('deadline_expired')
            reply = translate_control(current,selected.plan,BoundDecision.for_frame(current,selected.arbitration),
                                      opened_s=opened,now_s=now,deadline_s=deadline,limits=self._limits,
                                      steering_profile=self._steering)
        except Exception as exc:
            # A decoder-valid frame can safely get an attributable stop. No
            # old plan or exception value is serialized to the control stream.
            print('Frame worker refused a frame: '+type(exc).__name__,file=sys.stderr)
            return stop('no_decision')
        return stop('deadline_expired') if monotonic()>=deadline else reply

    def _current_decision(self, instant, sim_s, deadline):
        from hybrid_drive.safety.arbiter import SlowDisposition

        if not self._wait or instant.arbitration is None or instant.worker_status!='pending':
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

    def close(self):
        if not self._closed:
            self._closed=True
            self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()


def serve(source, sink, worker):
    while True:
        packet = read_observation(source)
        if packet is None:
            return
        write_reply(sink,worker.handle(packet))
        sink.flush()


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
    parser.add_argument('--steering-calibration',nargs=4,type=float,metavar=('WHEELBASE_M','MAX_RAD','MIN_MPS','MAX_MPS'))
    args = parser.parse_args(argv)
    with _wire_stdout() as sink:
        from carla_steering import SimulatorSteeringProfile
        from hybrid_drive.safety.kinematics import KinematicLimits

        steering = SimulatorSteeringProfile(*args.steering_calibration) if args.steering_calibration else None
        # This is the CLI controller envelope, rechecked after the model's
        # own arbiter. The caller-configurable Python API receives explicit limits.
        limits = KinematicLimits(.5,20.,8.,20.)
        with BenchFrameWorker(load_object_time(args.factory),session=args.session,
                rear_axle_in_actor_ue_m=tuple(args.rear_axle_in_actor_ue_m),pinhole_verified=args.pinhole_verified,
                limits=limits,reply_budget_s=args.reply_budget_s,slow_budget_s=args.slow_budget_s,
                same_frame_wait_s=args.same_frame_wait_s,paused_simulator=args.paused_simulator,
                steering_profile=steering) as worker:
            serve(sys.stdin.buffer,sink,worker)


if __name__=='__main__':
    main()
