"""Opt-in A/B/C/D intervention policy for the simulated Bench2Drive study."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import sys
from time import monotonic

import numpy as np

from hybrid_drive.contracts.slow import SlowRequest
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope
from hybrid_drive.experiments.live_timed_session import LiveFrameDecision
from hybrid_drive.experiments.object_time_hybrid import TIMED_MODEL_VERSION
from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, _EGO_REAR_M, _EGO_WIDTH_M
from hybrid_drive.safety.arbiter import SafetyArbiter
from hybrid_drive.safety.selection import select_trajectory
from hybrid_drive.safety.timed_contact import measure_timed_contacts


MODES = ('A', 'B', 'C', 'D')
HORIZON_S = 2.5
OCCLUSION_THRESHOLD = .35
REACTION_S = .30
DECELERATION_MPS2 = 4.
CORRIDOR_STEP_S = .05


@dataclass(frozen=True)
class TriggerEvidence:
    fast_contact_time_s: float | None = None
    occluded_cells: int | None = None
    corridor_cells: int | None = None

    @property
    def triggered(self):
        return (self.fast_contact_time_s is not None or
                (self.corridor_cells is not None and self.corridor_cells > 0
                 and self.occluded_cells / self.corridor_cells > OCCLUSION_THRESHOLD))


def fast_fingerprint(plan):
    """Exact ordered geometry, with route/session-local names and times removed."""
    payload = [(c.candidate_id, c.trajectory.interval_s, c.trajectory.poses.tolist()) for c in plan.candidates]
    return sha256(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def trigger_evidence(ready, lead):
    if ready.forecast is None or lead is None:
        return TriggerEvidence()
    row = next(item for item in ready.forecast.base.diagnostics if item.candidate_id == lead)
    t = row.first_overlap_s
    contact = t if t is not None and 0 <= t <= HORIZON_S else None
    road = ready.forecast.current_road  # Never take coverage from the previous observation.
    if road is None:
        return TriggerEvidence(contact)
    candidate = next(c for c in ready.plan.candidates if c.candidate_id == lead)
    unseen, total = _unobserved_corridor(candidate.trajectory, ready.motion.vx_mps, road)
    return TriggerEvidence(contact, unseen, total)


def _unobserved_corridor(trajectory, measured_speed, road):
    # Sweep the nominal ego rectangle along Fast's path until a deterministic
    # stopping distance, clipped to the actual 2.5s plan support (no extrapolation).
    # This represents missing *current* visual support, not proven occlusion.
    speed = max(0., measured_speed)
    if np.max(np.abs(trajectory.poses[:, :2])) > 150.:
        raise ValueError('Braking corridor exceeds the bounded study planning envelope')
    stop_m = speed * REACTION_S + speed**2 / (2 * DECELERATION_MPS2)
    poses = np.vstack(([0., 0., 0.], trajectory.poses))
    stamps = np.r_[0., trajectory.times_s]
    # The hard bound is part of the pilot mask's resolution contract.
    times = np.arange(0., min(HORIZON_S, stamps[-1]) + 1e-10, CORRIDOR_STEP_S)
    distance = np.r_[0., np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).cumsum()]
    if stop_m <= 0. or distance[-1] <= 0.:
        return 0, 0
    end_m = min(stop_m, distance[-1])
    # Include the exact clipped endpoint in addition to the nominal 50 ms samples.
    ends = np.flatnonzero(distance >= end_m)
    end_index = int(ends[0])
    end_s = stamps[end_index - 1] + (stamps[end_index] - stamps[end_index - 1]) * (
        (end_m - distance[end_index - 1]) / (distance[end_index] - distance[end_index - 1]))
    times = np.r_[times[times <= end_s], end_s]
    x, y = (np.interp(times, stamps, xy)[:, None, None] for xy in poses[:, :2].T)
    yaw = np.interp(times, stamps, np.unwrap(poses[:, 2]))[:, None, None]
    step = road.grid.step_m
    # Extend the grid lattice beyond its bounds; such cells are unobserved, not
    # silently dropped. The fixed lattice origin is part of the mask contract.
    reach = max(_EGO_FRONT_M, _EGO_REAR_M) + _EGO_WIDTH_M / 2
    rows, cols = (np.arange(int(np.floor((v.min() - reach - origin) / step)),
                           int(np.floor((v.max() + reach - origin) / step)) + 1)
                  for v, origin in ((x, road.grid.x_min), (y, road.grid.y_min)))
    px = road.grid.x_min + (rows[:, None] + .5) * step
    py = road.grid.y_min + (cols[None, :] + .5) * step
    gx, gy = px - x, py - y
    c, s = np.cos(yaw), np.sin(yaw)
    fx, fy = gx * c + gy * s, -gx * s + gy * c
    swept = ((fx >= -_EGO_REAR_M) & (fx <= _EGO_FRONT_M) & (abs(fy) <= _EGO_WIDTH_M / 2)).any(axis=0)
    swept &= ~((px >= -_EGO_REAR_M) & (px <= _EGO_FRONT_M) & (abs(py) <= _EGO_WIDTH_M / 2))
    keep_x = (0 <= rows) & (rows < road.grid.rows)
    keep_y = (0 <= cols) & (cols < road.grid.cols)
    covered = int((swept[np.ix_(keep_x, keep_y)] & road.known[np.ix_(rows[keep_x], cols[keep_y])]).sum())
    total = int(swept.sum())
    return total - covered, total


def _geometry_only(ready, fast):
    """Require a measured shared-source clearance improvement over the Fast lead."""
    lead = fast.selection.candidate_id
    if lead is None or ready.forecast is None:
        return fast
    forecast = ready.forecast
    contacts = measure_timed_contacts(ready.plan, forecast.scene.boxes)
    actor_ids = frozenset(contacts.actor_ids)
    road_order = {(r.left_id, r.right_id) if r.winner_id == r.left_id else (r.right_id, r.left_id)
                  for r in forecast.paired_road.comparisons if r.winner_id is not None}
    supported = []
    for assessment in fast.selection.assessments:
        name = assessment.candidate_id
        if name == lead or not assessment.report.within_limits or (lead, name) in road_order:
            continue
        delta = contacts.compare(lead, name, actor_ids)
        if (delta.supports_switch and not (delta.introduced or delta.deepened_contact
                                           or delta.prolonged_initial_contact or delta.initial_overlap_actors)):
            supported.append(name)
    if not supported:
        return fast
    preferred = min(supported, key=lambda name: contacts.residual_risk(name, actor_ids, frozenset()))
    selection = select_trajectory(ready.plan, ready.motion, _LIMITS, _BRAKING, (lead,), preferred_candidate_id=preferred)
    return replace(fast, selection=selection)


@dataclass(frozen=True)
class _Review:
    ready: object
    fast: LiveFrameDecision
    request: SlowRequest
    future: object


class StudyPolicy:
    def __init__(self, backend, mode, slow_budget_s):
        if mode not in MODES:
            raise ValueError('Expected precisely one study mode A/B/C/D')
        self._backend, self._mode, self._budget = backend, mode, slow_budget_s
        self._arbiter = SafetyArbiter(_LIMITS, _BRAKING)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mv-study-slow') if mode in ('C', 'D') else None
        self._flight = None
        self._review = None

    def advance(self, pair, *, deadline, wait_s, trace, route_intent=None, input_audit=False, capture_bank=False,
                continuous=False):
        self._review = None
        try:
            ready = self._backend.prepare_fast(*pair[:2])
            if route_intent is not None:
                from hybrid_drive.experiments.route_guidance import guide_prepared
                ready = guide_prepared(ready, route_intent)
        except OutOfPlanningEnvelope:
            answer = LiveFrameDecision(None, None, 'not_requested', 'outside_fast_envelope')
            return answer, answer
        current = pair[1]
        if (ready.current.content_sha256 != current.content_sha256 or
                (ready.plan.snapshot_id, ready.plan.t_ref_s) != (current.snapshot_id, current.ref_time_us / 1e6)):
            raise ValueError('Fast did not prepare a plan for the current capture')
        plan = ready.plan
        original = self._arbiter.decide(plan, ready.motion, now_monotonic_s=monotonic(), now_sim_s=plan.t_ref_s)
        fast = LiveFrameDecision(plan, original, 'fast_only')
        lead = original.selection.candidate_id
        trace.update(fast_candidates_sha256=fast_fingerprint(plan), fast_choice_id=lead,
                     fast_ready_s=monotonic(), trigger='disabled', study_mode=self._mode)
        if capture_bank:
            trace.update(plan_reference_pose={'x':plan.reference_pose.x,'y':plan.reference_pose.y,
                                             'heading':plan.reference_pose.heading},
                         candidate_poses=[{'candidate_id':c.candidate_id,'interval_s':c.trajectory.interval_s,
                                           'ego_poses':c.trajectory.poses.tolist()} for c in plan.candidates],
                         fast_eligible_ids=[a.candidate_id for a in original.selection.assessments if a.report.within_limits])
        evidence = trigger_evidence(ready, lead)
        trace.update(fast_contact_time_s=evidence.fast_contact_time_s, occluded_cells=evidence.occluded_cells,
                     corridor_cells=evidence.corridor_cells)
        if self._mode == 'A':
            if input_audit:
                trace['input_ablation'] = self._backend.ablate_slow_inputs(ready, lambda: pair[2:])
            return fast, fast
        if self._mode == 'B':
            decision = _geometry_only(ready, original)
            status = 'geometry_changed' if decision.selection.candidate_id != lead else 'geometry_unchanged'
            return LiveFrameDecision(plan, decision, status), fast

        trace['trigger'] = 'not_triggered'
        if not evidence.triggered or lead is None:
            return fast, fast
        if sum(a.report.within_limits for a in original.selection.assessments) < 2:
            trace['trigger'] = 'no_competing_paths'
            return fast, fast
        was_busy = self._flight is not None and not self._flight.done()
        self._drain_completion_trace()
        if was_busy:
            trace['trigger'] = 'busy'
            return LiveFrameDecision(plan, original, 'skipped_worker_busy'), fast
        started = monotonic()
        expires = min(started + self._budget, deadline - .005)
        if expires <= started:
            trace['trigger'] = 'frame_budget_exhausted'
            return fast, fast
        request = SlowRequest(f'{plan.plan_id}-study', plan, started, expires, plan.t_ref_s, TIMED_MODEL_VERSION)
        flight = self._pool.submit(_inspect,self._backend,ready,pair[2:],request,self._mode)
        flight.request_id = request.request_id
        self._flight = flight
        review = _Review(ready,fast,request,flight)
        trace.update(trigger='launched', slow_request_id=request.request_id,
                     slow_submitted_s=started, slow_deadline_s=expires)
        if continuous:
            self._review = review
            return replace(fast,worker_status='slow_pending'),fast
        selected = self._read_review(review, min(wait_s,max(0.,expires-monotonic())), trace)
        return selected,fast

    def invalidate_review(self):
        self._review = None

    def poll_review(self, trace):
        review = self._review
        if review is None:
            return None,'review_inactive'
        if monotonic() >= review.request.deadline_monotonic_s:
            self._review = None
            return None,'review_expired'
        if not review.future.done():
            return None,'review_pending'
        # Exactly one final answer for this source regardless of its contents.
        self._review = None
        selected = self._read_review(review,0.,trace)
        if selected.worker_status != 'slow_changed':
            return None,selected.worker_status
        return (selected,review.fast),'slow_changed'

    def _read_review(self, review, wait_s, trace):
        fast, ready, request = review.fast, review.ready, review.request
        plan, original = ready.plan, fast.arbitration
        lead = original.selection.candidate_id
        expires = request.deadline_monotonic_s
        trace['slow_request_id'] = request.request_id
        try:
            advice, started_inference, finished, audit = review.future.result(timeout=wait_s)
        except TimeoutError:
            return replace(fast,worker_status='slow_wait_expired' if wait_s else 'slow_pending')
        except Exception as exc:
            trace['slow_error_type'] = type(exc).__name__
            return replace(fast,worker_status='worker_error')
        trace.update(slow_start_s=started_inference, slow_finished_s=finished, slow_proposed_id=advice.proposed)
        if (advice.request is not request or (advice.eligible and advice.eligible[0] != lead)
                or (advice.proposed is not None and advice.proposed not in advice.eligible)):
            return replace(fast,worker_status='slow_plan_mismatch')
        if monotonic() >= expires or (self._mode == 'D' and audit is None):
            return replace(fast,worker_status='slow_reply_expired')
        if self._mode == 'D':
            trace['safety_veto'] = audit.disposition
            result = audit.result
        else:
            result = advice.unguarded()
        trace.update(explanation=result.explanation, slow_result=result.status.value,
                     slow_accepted_proposal=result.preferred_candidate_id)
        now = monotonic()
        if now >= expires:
            return replace(fast,worker_status='slow_reply_expired')
        decision = self._arbiter.decide(plan, ready.motion, now_monotonic_s=now, now_sim_s=plan.t_ref_s,
                                        request=request, result=result, received_at_monotonic_s=finished)
        changed = decision.selection.candidate_id != lead
        return LiveFrameDecision(plan, decision if changed else original,
                                 'slow_changed' if changed else 'slow_kept_fast')

    def _drain_completion_trace(self):
        if self._flight is not None and self._flight.done():
            _log_completion(self._flight.request_id, self._flight)
            self._flight = None

    def close(self):
        self._drain_completion_trace()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


def _inspect(backend, ready, independent_pair, request, mode):
    started = monotonic()
    advice = backend.advise(ready, lambda: independent_pair, request)
    finished = monotonic()
    audit = advice.grounded() if mode == 'D' and finished < request.deadline_monotonic_s else None
    return advice, started, finished, audit


def _log_completion(request_id, future):
    if future.cancelled():
        event = {'request_id':request_id,'status':'cancelled'}
    elif future.exception() is not None:
        event = {'request_id':request_id,'status':'error','error_type':type(future.exception()).__name__}
    else:
        advice, started, finished, audit = future.result()
        event = {'request_id':request_id,'status':'returned','start_s':started,'end_s':finished,
                 'proposed_id':advice.proposed, 'geometry':audit.disposition if audit is not None else None}
    sys.stderr.write('MV_SLOW_COMPLETION ' + json.dumps(event,sort_keys=True,allow_nan=False) + '\n')
    sys.stderr.flush()
