"""A 20 Hz, sensor-only rear-axle odometry pilot for the CARLA wire adapter.

No CARLA client, maps or vehicle actors. Python 3.7 stdlib only. The caller
must verify the planar, no-side-slip profile before selecting this producer.
"""

from dataclasses import dataclass
from math import asinh, cos, degrees, expm1, hypot, isfinite, pi, radians, sin, tan
from numbers import Integral, Real
from typing import Optional, Tuple

from carla_wire import FRAME_PERIOD_US, FrameStamp, NavFix, matches_fixed_tick_grid


GPS, IMU, SPEED = 'NAV_GNSS', 'NAV_IMU', 'NAV_SPEED'
SENSOR_IDS = frozenset((GPS, IMU, SPEED))
_EARTH_RADIUS_M = 6_378_137.
_MAX_LOCAL_M = 2_500.
_MAX_SPEED_MPS = 65.
_STATIONARY_SPEED_NOISE_MPS = .005
_MAX_ACCEL_MPS2 = 25.
_MAX_YAW_RATE_RPS = 2.5
_MAX_GAP_TICKS = 5
_GNSS_RESIDUAL_M = 4.
_GNSS_RESPONSE_S = .5


@dataclass(frozen=True)
class NavSample:
    stamp: FrameStamp
    reason: str
    fix: Optional[NavFix] = None


@dataclass(frozen=True)
class _Estimate:
    stamp: FrameStamp
    xyz: Tuple[float, ...]
    heading_rad: float
    speed_mps: float


class PlanarNavFixProducer:
    """Consume only current-frame GNSS/IMU/speed data from SENSORS.

    The producer does not emit a fix for the first valid frame, invalid
    samples, or the first observation after a small gap. A gap over 250 ms
    requires starting another producer and camera history, not rebasing a
    live episode. In the adapter, clear the temporal history on any omission.
    """

    def __init__(self, *, session, rear_axle_in_actor_ue_m, planar_verified):
        if planar_verified is not True:
            raise ValueError('This producer requires a verified planar, no-side-slip profile')
        x, y, z = _vector(rear_axle_in_actor_ue_m, 3, 'rear axle')
        if x >= 0. or y != 0. or hypot(x, z) > 3.:
            raise ValueError('Use the calibrated centered rear axle within the sensor mounting limit')
        self._session = FrameStamp(session, 0, 0).session
        self._mount = (x, y, z)
        self._first = self._last_frame = self._origin = self._estimate = None

    def sensor_specs(self):
        x, y, z = self._mount
        return [
            dict(type='sensor.other.gnss', id=GPS, x=x, y=y, z=z),
            dict(type='sensor.other.imu', id=IMU, x=0., y=0., z=0., roll=0., pitch=0., yaw=0.),
            dict(type='sensor.speedometer', id=SPEED),
        ]

    def update(self, nav_data, *, frame, game_time_s):
        if type(nav_data) is not dict or set(nav_data) - SENSOR_IDS:
            raise ValueError('Pass only the permitted navigation fields, not a simulator object or full observation')
        seconds = _number(game_time_s, 'episode clock')
        if not 0. <= seconds <= 24 * 3600:
            raise ValueError('Episode clock is outside the wire bounds')
        stamp = FrameStamp(self._session, frame, round(seconds * 1_000_000))
        self._observe_clock(stamp)
        if set(nav_data) != SENSOR_IDS:
            return NavSample(stamp, 'missing_sensor')
        try:
            gnss, imu, speed = (_frame_value(nav_data[key], stamp.frame) for key in (GPS, IMU, SPEED))
        except ValueError:
            return NavSample(stamp, 'sensor_frame_mismatch')
        try:
            position, heading, velocity = _read_observation(gnss, imu, speed)
        except ValueError:
            return NavSample(stamp, 'invalid_sensor')
        return self._advance(stamp, position, heading, velocity)

    def local_waypoint(self, gps):
        if self._origin is None:
            raise RuntimeError('Initialize GNSS origin before projecting route waypoints')
        return _relative_ue(self._origin, gps)

    def _observe_clock(self, stamp):
        if self._last_frame is not None and stamp.frame <= self._last_frame:
            raise ValueError('Duplicate or out-of-order navigation frame')
        if self._first is not None:
            if not matches_fixed_tick_grid(self._first, stamp):
                raise ValueError('Navigation frame and game clock disagree at fixed 20 Hz')
        else:
            self._first = stamp
        self._last_frame = stamp.frame

    def _advance(self, stamp, position, heading, velocity):
        previous = self._estimate
        if previous is None:
            self._origin = position
            self._estimate = _Estimate(stamp, (0., 0., 0.), heading, velocity)
            return NavSample(stamp, 'warming_up')
        gap = stamp.frame - previous.stamp.frame
        if gap > _MAX_GAP_TICKS:
            return NavSample(stamp, 'navigation_lost')
        measured = _relative_ue(self._origin, position)
        if max(hypot(measured[0], measured[1]), abs(measured[2])) > _MAX_LOCAL_M:
            return NavSample(stamp, 'outside_local_frame')

        dt = gap * (FRAME_PERIOD_US / 1_000_000.)
        yaw_rate = _signed_angle(heading - previous.heading_rad) / dt
        ax = (velocity - previous.speed_mps) / dt
        ay = velocity * yaw_rate
        if abs(yaw_rate) > _MAX_YAW_RATE_RPS or max(abs(ax), abs(ay)) > _MAX_ACCEL_MPS2:
            return NavSample(stamp, 'outside_planar_motion_profile')

        x, y, z = previous.xyz
        predicted = (
            x + .5 * dt * (previous.speed_mps * cos(previous.heading_rad) + velocity * cos(heading)),
            y + .5 * dt * (previous.speed_mps * sin(previous.heading_rad) + velocity * sin(heading)),
            z,
        )
        residual = tuple(value - guess for value, guess in zip(measured, predicted))
        if hypot(hypot(residual[0], residual[1]), residual[2]) > _GNSS_RESIDUAL_M:
            return NavSample(stamp, 'gnss_outlier')
        blend = -expm1(-dt / _GNSS_RESPONSE_S)
        xyz = tuple(guess + blend * diff for guess, diff in zip(predicted, residual))
        self._estimate = _Estimate(stamp, xyz, heading, velocity)
        if gap != 1:
            return NavSample(stamp, 'warming_up_after_gap')
        fix = NavFix(stamp, (*xyz, 0., 0., degrees(heading)), (velocity, 0., ax, ay))
        return NavSample(stamp, 'ready', fix)


def _read_observation(gnss, imu, speed):
    lat, lon, alt = _vector(gnss, 3, 'GNSS')
    if not -85. <= lat <= 85. or not -180. <= lon <= 180. or abs(alt) > 100_000.:
        raise ValueError('GNSS outside the local Mercator profile')
    *_, compass = _vector(imu, 7, 'IMU')
    if not -1e-6 <= compass <= 2 * pi + 1e-6:
        raise ValueError('IMU compass must be radians modulo a revolution')
    if type(speed) is not dict or set(speed) != {'speed'}:
        raise ValueError('Expected the Bench2Drive signed forward speedometer')
    velocity = _number(speed['speed'], 'speedometer')
    if not -_STATIONARY_SPEED_NOISE_MPS <= velocity <= _MAX_SPEED_MPS:
        raise ValueError('Reverse and out-of-profile speed are unsupported')
    # The CARLA speedometer can report tiny negative velocities while stopped.
    return (lat, lon, alt), _signed_angle(compass - pi / 2), max(0., velocity)


def _relative_ue(origin, measured):
    lat0, lon0, alt0 = origin
    lat, lon, alt = measured
    phi0, phi = radians(lat0), radians(lat)
    scale = _EARTH_RADIUS_M * cos(phi0)
    return (
        scale * _signed_angle(radians(lon - lon0)),
        -scale * (asinh(tan(phi)) - asinh(tan(phi0))),
        alt - alt0,
    )


def _signed_angle(theta):
    return (theta + pi) % (2 * pi) - pi


def _frame_value(packet, frame):
    if (type(packet) is not tuple or len(packet) != 2 or isinstance(packet[0], bool)
            or not isinstance(packet[0], Integral) or packet[0] != frame):
        raise ValueError('Missing same-frame sensor data')
    return packet[1]


def _vector(value, count, label):
    if type(value) not in (tuple, list):
        try:
            value = memoryview(value)
        except TypeError as exc:
            raise ValueError(label + ' must contain numeric values') from exc
        if value.shape != (count,) or value.format != 'd' or not value.c_contiguous:
            raise ValueError(label + ' must be a contiguous native float64 vector')
    if len(value) != count:
        raise ValueError(label + ' has the wrong number of values')
    return tuple(_number(item, label) for item in value)


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(label + ' must be a finite real number')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(label + ' exceeds the numeric range') from exc
    if not isfinite(value):
        raise ValueError(label + ' must be a finite real number')
    return value
