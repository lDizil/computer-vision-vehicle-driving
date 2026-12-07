"""Opt-in calibrated steering for the CARLA simulator seam only."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, atan2, cos, hypot, pi, remainder, sin

from hybrid_drive.contracts._validation import finite_real


_POSE_EPS = 1e-8
_ARC_HEADING_TOL_RAD = .12
_PREVIEW_STEER_TOL_RAD = .08


@dataclass(frozen=True)
class SimulatorSteeringProfile:
    """Effective single-track steering calibration over a tested speed range.

    The angle is the *effective* equivalent wheel angle at normalized input
    ±1, not an uncalibrated wheel asset parameter. This profile assumes an
    approximately linear symmetric response, including the simulator's
    speed-dependent steering curve, within the supplied speed interval.
    """

    wheelbase_m: float
    max_wheel_angle_rad: float
    min_speed_mps: float
    max_speed_mps: float
    min_lookahead_m: float = 1.5
    max_lookahead_m: float = 6.

    def __post_init__(self):
        for field in ('wheelbase_m', 'max_wheel_angle_rad', 'min_speed_mps', 'max_speed_mps',
                      'min_lookahead_m', 'max_lookahead_m'):
            object.__setattr__(self, field, finite_real(getattr(self, field), field))
        if not (1. <= self.wheelbase_m <= 6. and .05 <= self.max_wheel_angle_rad <= pi/3.
                and 0. <= self.min_speed_mps < self.max_speed_mps <= 25.
                and .5 <= self.min_lookahead_m < self.max_lookahead_m <= 12.):
            raise ValueError('Steering calibration is outside the simulator prototype profile')


@dataclass(frozen=True)
class SteeringRequest:
    ue_steer: float
    first_interval_arc_m: float


def request_steering(trajectory, motion, profile: SimulatorSteeringProfile, *,
                     allow_calibrated_zero_speed=False) -> SteeringRequest | None:
    """Depend only on owned poses in the anchored rear-axle candidate."""
    dt = trajectory.interval_s
    v = motion.vx_mps
    at_rest = (allow_calibrated_zero_speed and profile.min_speed_mps == 0.
               and 0. <= v <= _POSE_EPS and abs(motion.vy_mps) <= _POSE_EPS)
    if (not .05 <= dt <= 1. or not profile.min_speed_mps <= v <= profile.max_speed_mps
            or (not at_rest and (v <= _POSE_EPS or abs(motion.vy_mps) > .25
                                 or abs(atan2(motion.vy_mps, v)) > _ARC_HEADING_TOL_RAD))):
        return None

    previous = (0., 0., 0.)
    first_interval = None
    prefix_angles = []
    preview_angle = None
    for pose in trajectory.poses:
        now = tuple(float(value) for value in pose)
        arc = _segment_arc(previous, now)
        if arc is None:
            return None
        distance, heading_change = arc
        if (distance / dt > profile.max_speed_mps
                or distance > 0. and abs(atan(profile.wheelbase_m*heading_change/distance)) > profile.max_wheel_angle_rad):
            return None
        if first_interval is None:
            first_interval = distance
        previous = now
        if preview_angle is not None:
            continue

        x, y, heading = now
        chord = hypot(x, y)
        if not _POSE_EPS < chord <= profile.max_lookahead_m or x <= _POSE_EPS:
            return None
        if abs(remainder(heading - 2*atan2(y, x), 2*pi)) > _ARC_HEADING_TOL_RAD:
            return None
        angle = atan(profile.wheelbase_m*(2*y / chord**2))
        if abs(angle) > profile.max_wheel_angle_rad:
            return None
        prefix_angles.append(angle)
        if chord >= profile.min_lookahead_m:
            preview_angle = angle

    if at_rest and preview_angle is None and prefix_angles:
        preview_angle = prefix_angles[-1]
    if preview_angle is None or any(abs(angle-preview_angle) > _PREVIEW_STEER_TOL_RAD for angle in prefix_angles):
        return None
    if not profile.min_speed_mps <= 2*first_interval/dt - v <= profile.max_speed_mps:
        return None
    # MV lateral y/heading are left-positive, CARLA VehicleControl is right-positive.
    return SteeringRequest(-preview_angle / profile.max_wheel_angle_rad, first_interval)


def _segment_arc(previous, now):
    x, y, heading = previous
    x1, y1, heading1 = now
    delta = remainder(heading1-heading, 2*pi)
    dx, dy = x1-x, y1-y
    chord = hypot(dx, dy)
    if chord <= _POSE_EPS:
        return (0., 0.) if abs(delta) <= _POSE_EPS else None
    if abs(delta) >= pi/2. or abs(remainder(atan2(dy, dx) - (heading+delta/2.), 2*pi)) > _ARC_HEADING_TOL_RAD:
        return None
    # d = 2 R sin(|delta|/2); the covered arc is |delta| R, not forward x.
    return (chord if abs(delta) <= _POSE_EPS else chord * (delta/2.) / sin(delta/2.), delta)
