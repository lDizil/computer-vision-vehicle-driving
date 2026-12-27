"""Empirical steering and longitudinal control profiles for simulated CARLA."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import atan, atan2, hypot, isfinite, pi, remainder, sin

from hybrid_drive.contracts._validation import finite_real


_POSE_EPS = 1e-8
_ARC_HEADING_TOL_RAD = .12
_PREVIEW_STEER_TOL_RAD = .08


@dataclass(frozen=True)
class SimulatorSteeringProfile:
    """Effective single-track steering calibration over a tested speed range.

    The angle is the *effective* equivalent wheel angle at the maximum
    calibrated command magnitude, not an uncalibrated wheel asset parameter. This profile assumes an
    approximately linear symmetric response, including the simulator's
    speed-dependent steering curve, within the supplied speed interval.
    """

    wheelbase_m: float
    max_wheel_angle_rad: float
    min_speed_mps: float
    max_speed_mps: float
    min_lookahead_m: float = 1.5
    max_lookahead_m: float = 6.
    max_command: float = 1.

    def __post_init__(self):
        for field in ('wheelbase_m', 'max_wheel_angle_rad', 'min_speed_mps', 'max_speed_mps',
                      'min_lookahead_m', 'max_lookahead_m', 'max_command'):
            object.__setattr__(self, field, finite_real(getattr(self, field), field))
        if not (1. <= self.wheelbase_m <= 6. and .05 <= self.max_wheel_angle_rad <= pi/3.
                and 0. <= self.min_speed_mps < self.max_speed_mps <= 25.
                and .5 <= self.min_lookahead_m < self.max_lookahead_m <= 12.
                and 0. < self.max_command <= 1.):
            raise ValueError('Steering calibration is outside the simulator prototype profile')


@dataclass(frozen=True)
class SimulatorLongitudinalProfile:
    """Bounded velocity tracking with measured coast and launch effort.

    This is feedback, not an inverse model of CARLA's gear and brake dynamics.
    The feed-forward values seed closed-loop control under the measured speed band.
    """

    speed_mps: tuple
    coast_throttle: tuple
    launch_throttle: float
    max_throttle: float
    max_brake: float
    speed_gain: float
    deadband_mps: float

    def __post_init__(self):
        if (type(self.speed_mps) not in (tuple, list) or type(self.coast_throttle) not in (tuple, list)
                or not 2 <= len(self.speed_mps) == len(self.coast_throttle) <= 16):
            raise ValueError('Expected paired speed and coast-throttle knots')
        speeds = tuple(finite_real(v, 'speed knot') for v in self.speed_mps)
        coast = tuple(finite_real(v, 'coast throttle') for v in self.coast_throttle)
        for key in ('launch_throttle','max_throttle','max_brake','speed_gain','deadband_mps'):
            object.__setattr__(self, key, finite_real(getattr(self,key), key))
        if (speeds[0] != 0. or speeds[-1] > 25. or any(b <= a for a,b in zip(speeds, speeds[1:]))
                or not 0. < self.launch_throttle <= self.max_throttle <= 1.
                or any(not 0. <= value <= self.max_throttle for value in coast)
                or not 0. < self.max_brake <= 1. or not 0. < self.speed_gain <= 4.
                or not 0. <= self.deadband_mps <= .1):
            raise ValueError('Velocity feedback outside the calibrated actuator bounds')
        object.__setattr__(self, 'speed_mps', speeds)
        object.__setattr__(self, 'coast_throttle', coast)

    def command(self, speed, target_speed):
        if not (isfinite(speed) and isfinite(target_speed) and
                0. <= speed <= self.speed_mps[-1] and 0. <= target_speed <= self.speed_mps[-1]):
            return None
        error = target_speed - speed
        if target_speed <= _POSE_EPS or speed <= _POSE_EPS and target_speed <= self.deadband_mps:
            # At rest use the same physical brake as protective hold; no gas
            # can be requested by a stationary trajectory.
            return 0., 1. if speed <= .1 else self.max_brake
        if error < -self.deadband_mps:
            # Even small brake inputs can cause a large speed change at crawl speed.
            # Do not keep applying feed-forward traction to a slowing candidate.
            return 0., min(self.max_brake, self.speed_gain*(-error-self.deadband_mps))
        i = min(len(self.speed_mps)-2, bisect_right(self.speed_mps,speed)-1)
        low, high = self.speed_mps[i:i+2]
        a, b = self.coast_throttle[i:i+2]
        coast = a + (speed-low)/(high-low)*(b-a)
        throttle = coast + self.speed_gain*max(0.,error-self.deadband_mps)
        if speed < self.speed_mps[1] and error > self.deadband_mps:
            # Sustain a requested launch until the first measured rolling
            # speed. Keep steady and braking choices outside this floor.
            ratio = speed/self.speed_mps[1]
            launch_floor = self.launch_throttle + ratio*(self.coast_throttle[1]-self.launch_throttle)
            throttle = max(throttle, launch_floor)
        return min(self.max_throttle, throttle), 0.


@dataclass(frozen=True)
class SteeringRequest:
    ue_steer: float
    first_interval_arc_m: float
    second_interval_arc_m: float | None = None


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
    first_interval = second_interval = None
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
        elif second_interval is None:
            second_interval = distance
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
    return SteeringRequest(-profile.max_command * preview_angle / profile.max_wheel_angle_rad,
                           first_interval, second_interval)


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
