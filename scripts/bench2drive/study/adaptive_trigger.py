"""One causal Slow admission state per simulated route, shared rule for C and D."""
from dataclasses import dataclass, replace
from math import dist, remainder, tau
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hybrid_drive.fast.forecast_proposals import InitialOverlap
from carla_wire import FrameStamp, matches_fixed_tick_grid

TRIGGER_PROFILE = 'adaptive-overlap-v1'
OVERLAP_REPEAT_US = 250_000
VISIBILITY_REPEAT_US = 250_000
BRAKE_MEMORY_US = 250_000
VISIBILITY_RISE_PP = 20


def parameters():
    return dict(trigger_profile=TRIGGER_PROFILE, visibility_repeat_us=VISIBILITY_REPEAT_US,
                overlap_repeat_us=OVERLAP_REPEAT_US,
                brake_memory_us=BRAKE_MEMORY_US, visibility_rise_pp=VISIBILITY_RISE_PP)


@dataclass(frozen=True)
class RepeatAnchor:
    """Narrow eligibility for repeated rear overlap, never evidence of a 'safe' actor."""
    lead: str
    brake: float
    hit: 'InitialOverlap'

    def matches(self, other):
        if not other or self.lead != other.lead or self.brake != other.brake:
            return False
        a, b = self.hit.actor, other.hit.actor
        # A BEV cell is not a track: also constrain location, shape and motion.
        return (a.object_id == b.object_id
                and self.hit.initial_samples <= other.hit.initial_samples
                and dist(a.center_xyz, b.center_xyz) <= .25
                and dist(a.size_wlh, b.size_wlh) <= .5
                and dist(a.velocity_xy, b.velocity_xy) <= 1.
                and abs(remainder(a.yaw - b.yaw, tau)) <= .2
                and abs(a.confidence - b.confidence) <= .10
                and abs(self.hit.gap_m - other.hit.gap_m) <= .10
                and abs(self.hit.worst_gap_m - other.hit.worst_gap_m) <= .25)


def _rear_brake(evidence, control):
    if (evidence.fast_contact_time_s != 0. or evidence.next_entry_s is not None
            or len(evidence.initial_overlaps) != 1 or not evidence.lead
            or control is None or control[0] != 0. or control[1] != 0. or control[2] <= 0.):
        return None
    hit, = evidence.initial_overlaps
    if hit.actor.center_xyz[0] >= 0. or hit.initial_samples < 1:
        return None
    return RepeatAnchor(evidence.lead, control[2], hit)


@dataclass(frozen=True)
class Check:
    reason: str | None
    remaining_us: int
    visible_risk: bool
    unseen_ratio: float | None
    braking: bool
    repeat: bool = False


@dataclass(frozen=True)
class Schedule:
    stamp: FrameStamp | None = None
    regular_us: int | None = None
    min_unseen: float | None = None
    pending_brake_release: bool = False
    advice_brake_us: int | None = None
    anchor: RepeatAnchor | None = None
    reviewed: RepeatAnchor | None = None
    reviewed_us: int | None = None

    def observe(self, stamp, evidence, fast_control):
        """Advance Fast evidence, but commit a request only after the worker accepts it."""
        prev = self
        if (self.stamp is None or stamp.frame != self.stamp.frame + 1
                or not matches_fixed_tick_grid(self.stamp, stamp)):
            prev = Schedule()
        active = evidence.visibility_triggered
        ratio = evidence.occluded_cells / evidence.corridor_cells if active else None
        regular = prev.regular_us if active else None
        low = prev.min_unseen if active else None
        memory = prev.advice_brake_us
        if memory is not None and stamp.sim_us - memory >= BRAKE_MEMORY_US:
            memory = None
        gas = fast_control is not None and fast_control[1] > 0
        brake = fast_control is not None and fast_control[2] > 0
        remaining = max(0, regular + VISIBILITY_REPEAT_US - stamp.sim_us) if regular is not None else 0
        anchor = _rear_brake(evidence, fast_control)
        stable = (anchor is not None and prev.reviewed_us is not None
                  and stamp.sim_us - prev.reviewed_us < OVERLAP_REPEAT_US
                  and anchor.matches(prev.reviewed) and anchor.matches(prev.anchor))
        reason = None
        if evidence.fast_contact_time_s is not None and not stable:
            reason = 'contact'
        elif active and not remaining:
            reason = 'visibility'
        elif gas and memory is not None:
            reason = 'gas_after_slow_brake'
        elif active and gas and prev.pending_brake_release:
            reason = 'fast_brake_to_gas'
        elif active and low is not None and (ratio - low) * 100 >= VISIBILITY_RISE_PP - 1e-10:
            reason = 'visibility_worsened'
        minimum = min(low, ratio) if low is not None else ratio
        # Retry an unadmitted release only while the same risk and throttle persist.
        pending = brake or (active and gas and prev.pending_brake_release)
        state = Schedule(stamp, regular, minimum, pending, memory, anchor,
                         prev.reviewed if stable else None, prev.reviewed_us if stable else None)
        return state, Check(reason, remaining, active, ratio, brake, stable and reason is None)

    def submitted(self, check):
        if not check.reason or self.stamp is None:
            raise ValueError('No Slow request scheduled')
        # An extra check must not delay the next regular 250 ms check.
        regular = self.regular_us
        if check.visible_risk and check.reason in ('visibility', 'contact'):
            regular = self.stamp.sim_us
        return replace(self, regular_us=regular, min_unseen=check.unseen_ratio,
                       pending_brake_release=check.braking, reviewed=None, reviewed_us=None)

    def answered(self, stamp, brake, *, no_proposal=False):
        # Store only a cue to ask again, never a command or a past trajectory.
        if self.stamp != stamp:
            raise ValueError('Cannot bind a response to another observation')
        reviewed = self.anchor if no_proposal and not brake else None
        return replace(self, advice_brake_us=stamp.sim_us if brake else None,
                       reviewed=reviewed, reviewed_us=stamp.sim_us if reviewed else None)
