"""Local synthetic physics on a wall-paced clock, independent of the model exchange."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import hypot,isfinite,remainder,tau,radians
from pathlib import Path
from time import monotonic, sleep

from carla_frame_supervisor import FrameSupervisor
from carla_live_worker import SLOW_MODES
from carla_wire import CAMERA_NAMES,ControlReply,FrameStamp,ReviewPoll,resolve_reply
from reactive_occlusion_world import OCCLUSION_BRANCHES, OcclusionWireWorld
from reactive_wire_world import (
    FRAME_PERIOD_US,
    MAX_BRAKE_MPS2,
    MAX_THROTTLE_MPS2,
    OBSERVATION_STRIDE_TICKS,
    REAR_AXLE_IN_ACTOR_UE_M,
    _describe,
)


_HANDOVER_SPEED = 5.
_SESSION = 'mv-paired-handover-v5'
_STRIDE = OBSERVATION_STRIDE_TICKS
_REVIEW_MAX_AGE_S = .30
_REVIEW_MAX_SHIFT_M = .60
_REVIEW_MAX_SPEED_DELTA_MPS = .5
_REVIEW_MAX_INITIAL_SPEED_MPS = 12.
_TICK_S = FRAME_PERIOD_US / 1e6
_COAST = (0., 0., 0.)
_STOP = (0., 0., 1.)
_BINDING_FAILURES = frozenset(('stale_frame', 'invalid_timing', 'deadline_expired', 'controller_scope'))


class _PacedWorld(OcclusionWireWorld):
    def freeze_capture(self):
        # Rendering needs only this exact tick's pose, actor state and read-only geometry.
        snapshot = copy(self)
        snapshot._ego = replace(self._ego)
        snapshot._current = None
        snapshot._first_observed_visible_us = None
        snapshot._first_observed_visibility_cameras = ()
        return snapshot

    def state(self):
        return {'pose_xyz_rpy_ue': self._ego.pose, 'motion_ue': self._ego.motion}

    def advance_one(self, control):
        if self.termination is not None or control[0] != 0.:
            raise ValueError('Expected a nonterminal straight experimental plant')
        self._integrate(MAX_THROTTLE_MPS2 * control[1] - MAX_BRAKE_MPS2 * control[2], 0.)
        self._ticks += 1
        self._current = None
        self._sample_scene()


@dataclass(frozen=True)
class _Exchange:
    frame: int
    ready_wall_s: float
    observation: dict | None
    reply: ControlReply | None
    render_wall_s: float | None = None
    describe_wall_s: float | None = None
    wire_wall_s: float | None = None
    retired_reason: str | None = None
    failure: str | None = None
    visible_cameras: tuple[str, ...] = ()


class _AsyncExchange:
    def __init__(self, executor, supervisor, *, clock, pipe_budget_s):
        self._executor = executor
        self._supervisor = supervisor
        self._clock = clock
        self._pipe_budget = pipe_budget_s
        self._future = None
        self._review = None

    @property
    def busy(self):
        return self._future is not None

    @property
    def retired(self):
        return self.retired_reason is not None

    @property
    def retired_reason(self):
        return self._supervisor.retired_reason

    def submit(self, snapshot, due, deadline):
        if self.busy:
            raise RuntimeError('No queued captures')
        self._future = self._executor.submit(self._exchange, snapshot, due, deadline)

    def take(self, *, after_terminal=False):
        if self._future is None or (not after_terminal and not self._future.done()):
            return None
        result = self._future.result()
        self._future = None
        return result

    def submit_review(self, poll, until):
        if self._review is not None or self.busy or self.retired:
            return False
        self._review = self._executor.submit(self._poll,poll,until)
        return True

    @property
    def reviewing(self):
        return self._review is not None

    def take_review(self, *, after_terminal=False):
        if self._review is None or (not after_terminal and not self._review.done()):
            return None
        review,self._review = self._review,None
        return review.result()

    def _poll(self, poll, until):
        reply = self._supervisor.poll_review(poll,deadline_s=min(until,self._clock()+.040))
        return reply,self._clock()

    def _exchange(self, snapshot, due, deadline):
        start = self._clock()
        descr = rendered = sent = None
        reply = failure = None
        try:
            packet = snapshot.observe()
            rendered = self._clock()
            descr = _describe(packet)
            sent = self._clock()
            if sent < deadline:
                # The pipe can drain a late response without authorizing the old command.
                reply = self._supervisor.exchange(packet, deadline_s=due + self._pipe_budget)
            else:
                failure = 'render_missed_capture_window'
        except Exception as exc:
            failure = type(exc).__name__
        ready = self._clock()
        return _Exchange(
            snapshot.ticks, ready, descr, reply, rendered - start if rendered is not None else None,
            sent - rendered if sent is not None else None,
            ready - sent if reply is not None else None, self._supervisor.retired_reason, failure,
            snapshot._first_observed_visibility_cameras,
        )


@dataclass(frozen=True)
class _Accepted:
    reply: ControlReply
    frame: int
    until_wall_s: float
    leased_primary: bool
    lease_fallback: bool
    slow_update: bool = False
    source_pose: tuple[float,...] | None = None
    source_motion: tuple[float,...] | None = None


class _Actuator:
    """Resolve the lease at issuance of one bounded sample-and-hold command.

    Subsequent physics ticks integrate that same command, not a new use of the
    certificate. No reply is reissued or extended, and a pending stale reply
    cannot change an active hold.
    """

    def __init__(self, first_frame, origin, wall_step_s):
        self._carry_until_frame = first_frame + _STRIDE
        self._carry_until_wall = origin + _STRIDE * wall_step_s
        self._wall_period = _STRIDE * wall_step_s
        self._last = None
        self._pre_review = None

    def admit(self, result, *, session, newest_frame, frame, tick_wall_s, issue_wall_s, deadline_wall_s):
        if result.failure or result.retired_reason:
            return result.failure or 'transport_retired'
        if (result.frame != newest_frame or not 0 <= frame - result.frame < _STRIDE
                or issue_wall_s >= deadline_wall_s or result.ready_wall_s >= deadline_wall_s):
            return 'replaced_or_late'
        if result.ready_wall_s > tick_wall_s:
            return 'not_ready_at_tick'
        obs, reply = result.observation, result.reply
        stamp = FrameStamp(session, result.frame, result.frame * FRAME_PERIOD_US)
        if (not isinstance(reply, ControlReply) or obs is None
                or (obs['session'], obs['frame'], obs['sim_us']) != (stamp.session, stamp.frame, stamp.sim_us)):
            return 'invalid_exchange'
        checked = resolve_reply(stamp, obs['source_sha256'], reply, received_s=issue_wall_s, deadline_s=deadline_wall_s)
        if checked.status in _BINDING_FAILURES:
            return checked.status
        self._pre_review = None
        self._last = _Accepted(checked, frame, tick_wall_s + self._wall_period,
                               checked.lease is not None,reply.lease is not None and checked.lease is None,
                               source_pose=obs.get('pose_xyz_rpy_ue'),source_motion=obs.get('motion_ue'))
        return 'accepted'

    def admit_review(self,reply,*,newest_frame,frame,issued_s,source_deadline,state):
        active = self._last
        if (active is None or active.slow_update or reply.status!='candidate' or reply.lease is None
                or active.reply.status!='candidate' or active.leased_primary
                or reply.stamp!=active.reply.stamp or reply.stamp.frame!=newest_frame
                or reply.source_sha256!=active.reply.source_sha256
                or reply.lease.fallback_status!=active.reply.status
                or reply.lease.fallback_control!=active.reply.control
                or frame<active.frame or issued_s>=min(active.until_wall_s,source_deadline,reply.lease.expires_s)
                or (frame-reply.stamp.frame)*_TICK_S > _REVIEW_MAX_AGE_S
                or not _bounded_reaction(active,reply,state)):
            return False
        # Issuing a new bounded action on the same captured generation does
        # not grant the reviewed plan a new lease or a longer control window.
        # Lease governs this newly applied action; stop its effect at the
        # original Fast hold boundary, the next capture, or lease expiry.
        self._pre_review = active
        self._last = _Accepted(reply,frame,min(active.until_wall_s,source_deadline,reply.lease.expires_s),
                               True,False,True,active.source_pose,active.source_motion)
        return True

    def review_source(self, newest_frame):
        active=self._last
        if (active is None or active.reply.status!='candidate' or active.slow_update or active.leased_primary
                or active.reply.stamp.frame!=newest_frame):
            return None
        return ReviewPoll(active.reply.stamp,active.reply.source_sha256)

    def command(self, frame, issue_wall_s):
        active = self._last
        expired_revision = (active is not None and active.slow_update and issue_wall_s>=active.until_wall_s)
        if expired_revision:
            active = self._pre_review
        if active is not None and frame < active.frame + _STRIDE and issue_wall_s < active.until_wall_s:
            checked = active.reply
            return {
                'source': ('review_expired_fast_fallback' if expired_revision else
                           ('new_slow_revision' if active.slow_update else 'new_bound_reply') if active.frame==frame else
                           'retained_bound_reply'),
                'source_frame': checked.stamp.frame,
                'source_sha256': checked.source_sha256,
                'status': checked.status, 'control': checked.control, 'lease_fallback': active.lease_fallback,
                'leased_primary': active.leased_primary,
            }
        source = ('handover_coast' if active is None and frame < self._carry_until_frame
                  and issue_wall_s < self._carry_until_wall else 'watchdog_brake')
        return {'source': source, 'source_frame': None, 'source_sha256': None,
                'status': None, 'control': _COAST if source == 'handover_coast' else _STOP,
                'lease_fallback': False, 'leased_primary': False}



def _bounded_reaction(active, reply, state):
    if active.source_pose is None or active.source_motion is None:
        return False
    old_steer,old_throttle,old_brake=active.reply.control
    steer,throttle,brake=reply.control
    # Diagnostic only: a late rectified preview may reduce forward demand,
    # never initiate lateral motion, add thrust or release the current brake.
    if steer!=0. or old_steer!=0. or throttle>old_throttle or brake<old_brake:
        return False
    pose,motion=state['pose_xyz_rpy_ue'],state['motion_ue']
    before=active.source_pose
    speed=active.source_motion[0]
    return (0.<=speed<=_REVIEW_MAX_INITIAL_SPEED_MPS and abs(motion[0]-speed)<=_REVIEW_MAX_SPEED_DELTA_MPS
            and hypot(pose[0]-before[0],pose[1]-before[1])<=_REVIEW_MAX_SHIFT_M
            and abs(remainder(radians(pose[5]-before[5]),tau))<=.02)


def _drive(world,link,*,wall_rate,clock=monotonic,sleeper=sleep,review_budget_s=None):
    wall_step = _TICK_S / wall_rate
    first, origin = world.ticks, clock()
    session = world._session
    actuator = _Actuator(first, origin, wall_step)
    captures = {}
    trace = []
    current = pending = None
    review_final = None
    pending_review = None

    def scheduled(frame):
        return origin + (frame - first) * wall_step

    while world.termination is None:
        frame = world.ticks
        due = scheduled(frame)
        remaining = due - clock()
        if remaining > 0.:
            sleeper(remaining)
        capture_tick = (frame - first) % _STRIDE == 0
        if capture_tick:
            current = frame
        # Advance the source generation even if the previous renderer/worker
        # is occupied. No result from that old generation can now be admitted.
        result = link.take()
        if result is not None:
            _record(captures[result.frame], result, origin)
            if pending is not None:
                raise RuntimeError('The single-flight link produced overlapping results')
            pending = result
        if review_budget_s is not None:
            complete=link.take_review()
            if complete is not None:
                if pending_review is not None:
                    raise RuntimeError('Overlapping Slow reply polls in a single-flight link')
                pending_review=complete
        if capture_tick:
            capture_deadline = scheduled(frame + _STRIDE)
            if link.retired:
                disposition = 'transport_retired'
            elif link.busy or (review_budget_s is not None and link.reviewing):
                disposition = 'worker_or_render_busy'
            elif clock() >= capture_deadline:
                disposition = 'host_missed_capture_window'
            else:
                disposition = 'submitted'
                link.submit(world.freeze_capture(), due, capture_deadline)
            captures[frame] = {'frame': frame, 'sim_us': frame * FRAME_PERIOD_US, 'scheduled_wall_s': due - origin,
                               'admission_deadline_wall_s': capture_deadline - origin, 'dispatch': disposition}
        issued = clock()
        if pending is not None:
            verdict = actuator.admit(pending, session=session, newest_frame=current, frame=frame, tick_wall_s=due,
                                     issue_wall_s=issued, deadline_wall_s=scheduled(current + _STRIDE))
            if verdict != 'not_ready_at_tick':
                captures[pending.frame].update(admission=verdict, admission_checked_frame=frame,
                                               admission_checked_wall_s=issued - origin)
                pending = None
        if review_budget_s is not None:
            if pending_review is not None:
                reply,received = pending_review
                same_source = reply.stamp.frame==current
                if not same_source or received<=due:
                    accepted = same_source and actuator.admit_review(reply,newest_frame=current,frame=frame,
                                    issued_s=issued,source_deadline=scheduled(current+_STRIDE),state=world.state())
                    captures[reply.stamp.frame].setdefault('review_polls',[]).append({
                        'seen_on_frame':frame,'status':reply.status,'received_wall_s':received-origin,'applied':accepted,
                        'transport_fault':getattr(link,'retired_reason',None)})
                    if reply.status!='review_pending':
                        review_final=reply.stamp.frame
                    pending_review=None
            poll = actuator.review_source(current)
            if (poll is not None and pending_review is None and review_final!=current
                    and scheduled(current+_STRIDE)-issued>=.075
                    and issued-scheduled(current)<_REVIEW_MAX_AGE_S):
                link.submit_review(poll,min(scheduled(current+_STRIDE),issued+.045))
        command = actuator.command(frame, issued)
        before = world.state()
        world.advance_one(command['control'])
        trace.append({'frame': frame, 'sim_us': frame * FRAME_PERIOD_US, 'scheduled_wall_s': due - origin,
                      'issued_wall_s': issued - origin, 'issue_lateness_s': issued - due,
                      'before': before, 'applied': command, 'after': world.state()})

    ended = clock()
    # Teardown can drain one exchange only after the terminal physics tick.
    # This evidence is recorded, never applied.
    if pending is not None:
        captures[pending.frame]['admission'] = 'episode_already_terminal'
    drained = link.take(after_terminal=True)
    if drained is not None:
        _record(captures[drained.frame], drained, origin)
        captures[drained.frame]['admission'] = 'episode_already_terminal'
    if review_budget_s is not None:
        review = pending_review or link.take_review(after_terminal=True)
        if review is not None:
            reply,received = review
            captures[reply.stamp.frame].setdefault('review_polls',[]).append({
                'seen_on_frame':None,'status':reply.status,'received_wall_s':received-origin,'applied':False})
    return list(captures.values()), trace, ended - origin


def _record(row, exchange, origin):
    reply = exchange.reply
    row.update(observation=exchange.observation, ready_wall_s=exchange.ready_wall_s - origin,
               render_wall_s=exchange.render_wall_s, describe_wall_s=exchange.describe_wall_s,
               wire_wall_s=exchange.wire_wall_s, retired_reason=exchange.retired_reason,
               failure=exchange.failure, visible_cameras=exchange.visible_cameras)
    if reply is not None:
        row['reply'] = {'session': reply.stamp.session, 'frame': reply.stamp.frame,
                        'sim_us': reply.stamp.sim_us, 'source_sha256': reply.source_sha256,
                        'status': reply.status, 'control': reply.control,
                        'lease_expires_wall_s': None if reply.lease is None else reply.lease.expires_s - origin}


def run_paced_handover(branch,supervisor,*,wall_rate=1.,pipe_budget_s=1.5,camera_profile='near_stereo',review_budget_s=None):
    if (not isfinite(wall_rate) or not .25 <= wall_rate <= 1.
            or not isfinite(pipe_budget_s) or not .5 / wall_rate < pipe_budget_s <= 8.):
        raise ValueError('Expected .25–1 sim s per wall s and a separate, longer finite pipe budget')
    world = _PacedWorld(branch, session=_SESSION, approach='long', camera_profile=camera_profile)
    world._ego.x_m = -_HANDOVER_SPEED * _STRIDE * _TICK_S
    world._ego.speed_mps = _HANDOVER_SPEED
    world._approach = replace(world._approach, exit_tick=world._approach.exit_tick + _STRIDE,
                              deadline_ticks=world._approach.deadline_ticks + _STRIDE)
    lead = world.observe()
    init = supervisor.exchange(lead, deadline_s=monotonic() + 30.)
    if (init.status != 'no_decision' or supervisor.retired_reason is not None
            or (init.stamp, init.source_sha256) != (lead.stamp, lead.sha256)):
        raise RuntimeError('Native warmup did not acknowledge the bound prehistory capture')
    world.apply_reply(lead, ControlReply(lead.stamp, lead.sha256, 'candidate', _COAST))
    handover = world.state()
    if abs(handover['pose_xyz_rpy_ue'][0]) >= 1e-12 or handover['motion_ue'] != (_HANDOVER_SPEED, 0., 0., 0.):
        raise RuntimeError('The sealed 5 m/s handover did not reproduce')
    prehistory = _describe(lead)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='mv-paced-wire') as executor:
        link = _AsyncExchange(executor, supervisor, clock=monotonic, pipe_budget_s=pipe_budget_s)
        captures, trace, elapsed_wall = _drive(world,link,wall_rate=wall_rate,review_budget_s=review_budget_s)
    seen = next((row for row in captures if row.get('visible_cameras')), None)
    if seen is not None and world._first_observed_visible_us is None:
        world._first_observed_visible_us = seen['sim_us']
        world._first_observed_visibility_cameras = seen['visible_cameras']
    states = Counter(row['applied']['source'] for row in trace)
    admission = Counter(row.get('admission', row['dispatch']) for row in captures)
    faults = [{'frame': row['frame'], 'reason': row.get('retired_reason') or row.get('failure')
               or row.get('admission')} for row in captures
              if (row.get('retired_reason') or (row.get('failure') not in (None, 'render_missed_capture_window'))
                  or row.get('admission') in _BINDING_FAILURES or row.get('admission') == 'invalid_exchange')]
    return {
        'schema': 'mv-paced-handover-v1', 'scope': 'Wall-paced local synthetic plant; not CARLA or a road result',
        'branch': branch, 'prehistory_camera': prehistory, 'handover': handover,
        'config': {'wall_rate': wall_rate, 'physics_tick_us': FRAME_PERIOD_US, 'capture_stride_ticks': _STRIDE,
                   'pipe_budget_s': pipe_budget_s, 'watchdog_hold_ticks_from_admission': _STRIDE,
                   'start_speed_mps': _HANDOVER_SPEED, 'camera_profile': camera_profile,
                   'nonblocking_review_enabled':review_budget_s is not None},
        'captures': captures, 'ticks': trace,
        'metrics': {**world.metrics(), 'elapsed_after_handover_s': len(trace) * _TICK_S,
                    'wall_elapsed_s': elapsed_wall, 'command_tick_counts': dict(states),
                    'capture_dispositions': dict(admission), 'transport_faults': faults,
                    'candidate_ticks': sum(r['applied']['status'] == 'candidate' for r in trace),
                    'leased_primary_admissions': sum(r['applied']['leased_primary']
                                                    and r['applied']['source'] == 'new_bound_reply' for r in trace),
                    'accepted_slow_revisions':states.get('new_slow_revision',0),
                    'lease_fallback_admissions': sum(r['applied']['lease_fallback']
                                                    and r['applied']['source'] == 'new_bound_reply' for r in trace),
                    'leased_primary_ticks': sum(r['applied']['leased_primary'] for r in trace),
                    'lease_fallback_ticks': sum(r['applied']['lease_fallback'] for r in trace),
                    'host_ticks_later_than_a_full_period': sum(r['issue_lateness_s'] >= _TICK_S / wall_rate for r in trace),
                    'max_host_tick_lateness_s': max(r['issue_lateness_s'] for r in trace)},
    }


def compare_paced_effect(left, right):
    """Prove delivered control changes physics and later same-time pixels, not which mode is better."""
    profiles = [{k:v for k,v in run['config'].items() if k != 'nonblocking_review_enabled'} for run in (left,right)]
    if profiles[0]!=profiles[1] or any(left[k]!=right[k] for k in ('branch','prehistory_camera','handover')):
        raise ValueError('The paced arms must start with the same world, clocks and observations')
    first = None
    for a, b in zip(left['ticks'], right['ticks']):
        if a['frame'] != b['frame'] or a['before'] != b['before']:
            raise ValueError('The physical observations differ before any applied control changes')
        if a['applied']['control'] != b['applied']['control']:
            first = (a, b)
            break
    if first is None:
        return {'first_control_difference_us': None, 'control_effect_proved': False}
    a, b = first
    oa = {r['frame']: r['observation'] for r in left['captures'] if r.get('observation')}
    ob = {r['frame']: r['observation'] for r in right['captures'] if r.get('observation')}
    next_frame = next((f for f in sorted(oa.keys() & ob.keys()) if f > a['frame']
                       and oa[f]['pose_xyz_rpy_ue'] != ob[f]['pose_xyz_rpy_ue']
                       and oa[f]['pixel_sha256'] != ob[f]['pixel_sha256']), None)
    changed = ([name for name in CAMERA_NAMES
                if oa[next_frame]['camera_sha256'][name] != ob[next_frame]['camera_sha256'][name]]
               if next_frame is not None else [])
    return {'first_control_difference_us': a['sim_us'], 'shared_state': a['before'],
            'commands_at_first_difference': [a['applied'], b['applied']],
            'motion_after_difference': [a['after'], b['after']],
            'later_common_capture_frame': next_frame,
            'later_observations': None if next_frame is None else [oa[next_frame], ob[next_frame]],
            'changed_cameras': changed, 'control_effect_proved': a['after'] != b['after'] and bool(changed)}


def bind_worker_trace(result, log, *, mode):
    captures = {row['frame']: row for row in result['captures']}
    seen = set()
    faults = result['metrics']['transport_faults']
    for ln in log.read_text(errors='replace').splitlines():
        if not ln.startswith('MV_FRAME_TRACE '):
            continue
        item = json.loads(ln.removeprefix('MV_FRAME_TRACE '))
        frame = item['frame']
        if frame in seen:
            raise ValueError('Repeated worker frame in a single paced episode')
        seen.add(frame)
        if frame not in captures:
            if (item['session'], frame, item['source_sha256'], item['mode']) != (
                    _SESSION, result['prehistory_camera']['frame'], result['prehistory_camera']['source_sha256'], mode):
                raise ValueError('Unexpected uncaptured worker frame')
            continue
        row = captures[frame]
        obs = row.get('observation')
        if (obs is None or item['mode'] != mode or any(item[key] != obs[key] for key in
                                                      ('frame', 'sim_us', 'session', 'source_sha256'))):
            raise ValueError('Worker receipt does not bind to the same causal sample')
        if row.get('admission') == 'accepted':
            reply = row['reply']
            if (reply['status'], tuple(reply['control'])) != (item['status'], tuple(item['control'])):
                fall = item.get('lease')
                if fall is None or (reply['status'], tuple(reply['control'])) != (fall['status'], tuple(fall['control'])):
                    raise ValueError('Admitted wire reply differs from the emitting worker and its lease fallback')
                row['pipe_used_lease_fallback'] = True
        row['worker'] = item
    for row in captures.values():
        if row.get('admission') == 'accepted' and 'worker' not in row:
            faults.append({'frame': row['frame'], 'reason': 'missing_admitted_worker_receipt'})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('branch', choices=OCCLUSION_BRANCHES)
    parser.add_argument('mode', choices=(*SLOW_MODES,'A','D'))
    parser.add_argument('--launcher', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review-poll',action='store_true',help='receive the current Slow response via nonblocking polls (D only)')
    parser.add_argument('--wall-rate', type=float, default=1.,
                        help='simulation seconds per wall second (1.0 is wall-paced; other rates are diagnostics)')
    parser.add_argument('--pipe-budget-s', type=float, default=1.5,
                        help='wire drain timeout; never extends the capture admission window')
    parser.add_argument('--surface-lab-delivery-lag-s', type=float, default=0.)
    args = parser.parse_args(argv)
    if args.review_poll and args.mode!='D':
        parser.error('Current-generation review polls are scoped to the D diagnostic')
    launch, manifest = args.launcher.resolve(strict=True), args.manifest.resolve(strict=True)
    out = args.output.resolve()
    log = out.with_name(out.stem + '-worker.log')
    if out.exists() or log.exists():
        parser.error('Choose an unused output path')
    study_mode = args.mode in ('A','D')
    camera_profile = 'stock' if study_mode else 'near_stereo'
    values = [str(launch), '--worker', '--manifest', str(manifest), '--session', _SESSION,
              '--rear-axle-in-actor-ue-m', *map(str, REAR_AXLE_IN_ACTOR_UE_M), '--pinhole-verified',
              '--reply-budget-s', '4.' if study_mode else '1.', '--slow-budget-s', '.3' if study_mode else '6.',
              '--slow-mode', 'timed' if study_mode else args.mode,
              '--camera-profile', camera_profile, '--trace-frames',
              '--surface-lab-delivery-lag-s', str(args.surface_lab_delivery_lag_s)]
    if study_mode:
        values.extend(('--study-mode',args.mode,'--study-seed','0'))
    if args.review_poll:
        values.append('--study-review-poll')
    with log.open('xb') as diag:
        with FrameSupervisor(values, cwd=launch.parent, stderr_file=diag) as supervisor:
            result = run_paced_handover(args.branch,supervisor,wall_rate=args.wall_rate,
                                        pipe_budget_s=args.pipe_budget_s,camera_profile=camera_profile,
                                        review_budget_s=.3 if args.review_poll else None)
    bind_worker_trace(result,log,mode='timed' if study_mode else args.mode)
    result.update(mode=args.mode, manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                  surface_lab_delivery_lag_s=args.surface_lab_delivery_lag_s)
    data = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with out.open('xb') as stream:
        stream.write(data)
    print(json.dumps({'sha256': sha256(data).hexdigest(), 'metrics': result['metrics']}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
