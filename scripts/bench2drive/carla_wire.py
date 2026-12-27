"""Pinned CARLA SENSORS packets over caller-owned local streams; Python 3.7 stdlib only."""

from dataclasses import InitVar, dataclass, field
from hashlib import sha256
import json
from math import isfinite
from numbers import Integral, Real
from re import fullmatch
from struct import Struct
from typing import Optional, Tuple


MAX_STUDY_WAIT_S = 24.
LONGITUDINAL_PROFILE_FIELDS = frozenset((
    'speed_mps','coast_throttle','launch_throttle','max_throttle','max_brake','speed_gain','deadband_mps',
))

CAMERA_NAMES = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_L2", "CAM_R2", "CAM_B0")
WIDTH, HEIGHT = 1600, 900
CAMERA_SHAPE = (HEIGHT, WIDTH, 4)
CAMERA_BYTES = HEIGHT * WIDTH * 4
BODY_BYTES = len(CAMERA_NAMES) * CAMERA_BYTES
FRAME_PERIOD_US = 50_000
FOV_DEG = 90.
# Native actor attachment: x forward, y right, z up. Yaw is positive right.
CAMERA_MOUNTS = (
    (1.2, 0., 1.65, 0.),
    (.5, -.8, 1.55, -55.),
    (.5, .8, 1.55, 55.),
    (-.3, -.8, 1.55, -115.),
    (-.3, .8, 1.55, 115.),
    (-.7, 0., 1.65, 180.),
)
_MAX_EPISODE_US = 24 * 60 * 60 * 10**6
_PREFIX = Struct("!4sI")
_MAX_HEADER = 2048
_OBS_MAGIC = b"MVF1"
_REPLY_MAGIC = b"MVC1"
_POLL_MAGIC = b"MVP1"
_POLL_KEYS = frozenset(("session","frame","us","source_sha256"))
_OBS_KEYS = {"session", "frame", "us", "pose_xyz_rpy_ue", "motion_ue", "shape", "camera_names", "sha256"}
_REPLY_KEYS = {"session", "frame", "us", "source_sha256", "status", "control", "sha256"}
_STATUS = frozenset(("candidate", "no_decision", "stale_frame", "stale_plan", "deadline_expired",
                     "invalid_timing", "inadmissible", "controller_scope", "review_pending", "review_rejected"))
_STOP = (0., 0., 1.)


SURROUND_OVERLAP_LAB = "surround_overlap_lab"
REAR_OVERLAP_LAB = "rear_overlap_lab"
OVERLAP_LAB_PROFILES = (SURROUND_OVERLAP_LAB, REAR_OVERLAP_LAB)
CAMERA_PROFILES = ("stock", "near_stereo")
LOCAL_CAMERA_PROFILES = (*CAMERA_PROFILES, *OVERLAP_LAB_PROFILES)


def camera_geometry(profile="stock"):
    if profile not in LOCAL_CAMERA_PROFILES:
        raise ValueError("Unknown six-camera mounting profile")
    geometry=[]
    for i,(x,y,z,yaw) in enumerate(CAMERA_MOUNTS):
        if profile in ("near_stereo",*OVERLAP_LAB_PROFILES) and i in (1,2):
            geometry.append((x,y,z,(-28. if i==1 else 28.),-19.,140.))
        elif profile in OVERLAP_LAB_PROFILES and (i>=3 or profile==SURROUND_OVERLAP_LAB):
            # One locally tested optical variant. More rear overlap and a
            # front axial baseline; the number and order of cameras is fixed.
            if i==0:
                x=.1
            if i in (3,4):
                yaw=-146. if i==3 else 146.
            geometry.append((x,y,z,yaw,-18.,126. if i in (3,4) else 110.))
        else:
            geometry.append((x,y,z,yaw,0.,FOV_DEG))
    return tuple(geometry)


def camera_sensor_specs(profile="stock"):
    return [
        dict(type="sensor.camera.rgb", id=name, width=WIDTH, height=HEIGHT, fov=fov,
             x=x, y=y, z=z, yaw=yaw, pitch=pitch, roll=0.)
        for name, (x,y,z,yaw,pitch,fov) in zip(CAMERA_NAMES, camera_geometry(profile))
    ]


@dataclass(frozen=True)
class FrameStamp:
    session: str
    frame: int
    sim_us: int

    def __post_init__(self):
        if type(self.session) is not str or not fullmatch(r"[A-Za-z0-9_.-]{1,64}", self.session):
            raise ValueError("Expected a bounded ASCII run/session ID")
        if not _integer(self.frame, 2**53-1) or not _integer(self.sim_us, _MAX_EPISODE_US):
            raise ValueError("Invalid frame ID or integer episode time")
        object.__setattr__(self, "frame", int(self.frame))
        object.__setattr__(self, "sim_us", int(self.sim_us))


def matches_fixed_tick_grid(first, stamp):
    """Allow microsecond rounding and CARLA's float32 serialization of a 50 ms tick."""
    ticks = stamp.frame - first.frame
    if stamp.session != first.session or ticks <= 0:
        return False
    drift_us = abs(stamp.sim_us - first.sim_us - ticks * FRAME_PERIOD_US)
    # float32(0.05) differs by 0.000745058 microseconds per tick.
    return drift_us * 1_000_000 <= 1_000_000 + ticks * 746


@dataclass(frozen=True)
class NavFix:
    """Supplied by a trusted same-frame navigation source, not the simulator actor API."""

    stamp: FrameStamp
    pose_xyz_rpy_ue: Tuple[float, ...]
    motion_ue: Tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.stamp, FrameStamp):
            raise ValueError("Missing navigation frame binding")
        pose = _numbers(self.pose_xyz_rpy_ue, 6, 1e5)
        if any(abs(angle) > 360 for angle in pose[3:]):
            raise ValueError("Expected bounded UE roll, pitch, yaw in degrees")
        object.__setattr__(self, "pose_xyz_rpy_ue", pose)
        object.__setattr__(self, "motion_ue", _numbers(self.motion_ue, 4, 100.))


@dataclass(frozen=True)
class RouteIntent:
    """GPS global-plan preview in rear-axle FLU coordinates, no simulator truth."""

    forward_m: float
    left_m: float
    remaining_m: float
    approach_speed_mps: float = 6.

    def __post_init__(self):
        if (not _real(self.forward_m, 40.) or not _real(self.left_m, 40.)
                or not _real(self.remaining_m, 25_000.) or self.remaining_m < 0.
                or not _real(self.approach_speed_mps, 6.) or self.approach_speed_mps < 0.):
            raise ValueError('Invalid route intent in the current local frame')
        for field_name in ('forward_m','left_m','remaining_m','approach_speed_mps'):
            object.__setattr__(self,field_name,float(getattr(self,field_name)))


@dataclass(frozen=True)
class RawObservation:
    navigation: NavFix
    bgra: Tuple[bytes, ...] = field(repr=False)
    route_intent: Optional[RouteIntent] = None
    sha256: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.navigation, NavFix) or type(self.bgra) is not tuple or len(self.bgra) != len(CAMERA_NAMES):
            raise ValueError("Expected a trusted NavFix and six immutable camera buffers")
        if any(type(raw) is not bytes or len(raw) != CAMERA_BYTES for raw in self.bgra):
            raise ValueError("Every BGRA buffer must have the pinned dimensions")
        if self.route_intent is not None and not isinstance(self.route_intent, RouteIntent):
            raise ValueError("Route intent must be a validated same-frame navigation preview")
        h = sha256(_canonical(_observation_header(self)))
        for raw in self.bgra:
            h.update(raw)
        object.__setattr__(self, "sha256", h.hexdigest())

    @property
    def stamp(self):
        return self.navigation.stamp


@dataclass(frozen=True)
class ReviewPoll:
    stamp: FrameStamp
    source_sha256: str

    def __post_init__(self):
        if not isinstance(self.stamp,FrameStamp) or not _digest(self.source_sha256):
            raise ValueError('A review poll must bind the exact current wire observation')


@dataclass(frozen=True)
class SlowControlLease:
    expires_s: float
    fallback_status: str
    fallback_control: Tuple[float, ...]

    def __post_init__(self):
        if not _real(self.expires_s,1e12) or self.expires_s<=0.:
            raise ValueError("Expected a finite monotonic control expiry")
        fallback = _validated_control(self.fallback_status,self.fallback_control,True)
        object.__setattr__(self,"fallback_control",fallback)


@dataclass(frozen=True)
class ControlReply:
    stamp: FrameStamp
    source_sha256: str
    status: str
    control: Tuple[float, ...]  # UE steer, throttle, brake
    allow_steering: InitVar[bool] = False
    lease: Optional[SlowControlLease] = None

    def __post_init__(self, allow_steering):
        if not isinstance(self.stamp, FrameStamp) or not _digest(self.source_sha256):
            raise ValueError("Missing reply binding to the raw request")
        command = _validated_control(self.status,self.control,allow_steering)
        object.__setattr__(self,"control",command)
        if self.lease is not None:
            if not isinstance(self.lease,SlowControlLease):
                raise ValueError("Expected a typed Slow permission")
            _validated_control(self.lease.fallback_status,self.lease.fallback_control,allow_steering)


def _validated_control(status,control,allow_steering):
    if type(status) is not str or status not in _STATUS:
        raise ValueError("Invalid simulator controller disposition")
    steer,throttle,brake=_numbers(control,3,1.)
    if (type(allow_steering) is not bool or (steer!=0 and not allow_steering) or throttle<0 or brake<0
            or (throttle>0 and brake>0)):
        raise ValueError("Simulator command exceeds the enabled controller scope")
    if status!="candidate" and (steer,throttle,brake)!=_STOP:
        raise ValueError("Non-candidate output must use the explicit simulator stop command")
    return steer,throttle,brake


def lease_reply(primary, fallback, *, expires_s, allow_steering=False):
    if ((primary.stamp,primary.source_sha256)!=(fallback.stamp,fallback.source_sha256)
            or primary.lease is not None or fallback.lease is not None):
        raise ValueError("Both choices must bind the same current observation")
    if (primary.status,primary.control)==(fallback.status,fallback.control):
        return primary
    lease=SlowControlLease(expires_s,fallback.status,fallback.control)
    return ControlReply(primary.stamp,primary.source_sha256,primary.status,primary.control,
                        lease=lease,allow_steering=allow_steering)


def pack_sensors(camera_data, *, session, frame, game_time_s, navigation, route_intent=None):
    """Convert only the six ordinary RGB tuples returned by the official wrapper."""
    if not _real(game_time_s, _MAX_EPISODE_US / 10**6) or game_time_s < 0:
        raise ValueError("Invalid upstream GameTime seconds")
    stamp = FrameStamp(session, frame, round(game_time_s * 10**6))
    if not isinstance(navigation, NavFix) or navigation.stamp != stamp:
        raise ValueError("Navigation and camera bundle must bind the same GameTime frame")
    views = _camera_views(camera_data, frame=frame)
    return RawObservation(navigation, tuple(view.tobytes() for view in views), route_intent)


def validate_camera_frame(camera_data, *, frame):
    """Check even a non-inference tick, without copying its 34.56 MB of pixels."""
    _camera_views(camera_data, frame=frame)


def _camera_views(camera_data, *, frame):
    if type(camera_data) is not dict or set(camera_data) != set(CAMERA_NAMES):
        raise ValueError("Expected exactly the declared six RGB sensor IDs")
    views = []
    for name in CAMERA_NAMES:
        source = camera_data[name]
        if (type(source) is not tuple or len(source) != 2 or not _integer(source[0], 2**53-1)
                or source[0] != frame):
            raise ValueError("Mixed, stale or invalid camera frame: " + name)
        try:
            view = memoryview(source[1])
        except TypeError:
            raise ValueError("Expected raw BGRA memoryview: " + name)
        if (view.format != "B" or view.shape != CAMERA_SHAPE or not view.c_contiguous
                or view.nbytes != CAMERA_BYTES):
            raise ValueError("Unexpected BGRA dtype, shape or strides: " + name)
        views.append(view)
    return views


def write_observation(stream, packet):
    if not isinstance(packet, RawObservation):
        raise ValueError("Expected a typed observation packet")
    header = _observation_header(packet)
    header["sha256"] = packet.sha256
    _write_header(stream, _OBS_MAGIC, header)
    for raw in packet.bgra:
        _write_all(stream, raw)


def read_observation(stream):
    header = _read_header(stream,_OBS_MAGIC,_OBS_KEYS,optional_keys={"route_intent"})
    return None if header is None else _read_observation_body(stream,header)


def write_review_poll(stream, poll):
    if not isinstance(poll,ReviewPoll):
        raise ValueError('Expected immutable review poll')
    header = _stamp_dict(poll.stamp)
    header['source_sha256'] = poll.source_sha256
    _write_header(stream,_POLL_MAGIC,header)


def read_study_request(stream):
    specs = {_OBS_MAGIC:(_OBS_KEYS,{'route_intent'}),_POLL_MAGIC:(_POLL_KEYS,frozenset())}
    result = _read_header_variant(stream,specs)
    if result is None:
        return None
    marker, header = result
    if marker == _POLL_MAGIC:
        return ReviewPoll(_stamp(header),header['source_sha256'])
    return _read_observation_body(stream,header)


def _read_observation_body(stream,header):
    shape = header["shape"]
    if (header["camera_names"] != list(CAMERA_NAMES) or shape != [len(CAMERA_NAMES), *CAMERA_SHAPE]
            or any(type(dim) is not int for dim in shape) or not _digest(header["sha256"])):
        raise ValueError("Unexpected source roster, format or digest")
    nav = NavFix(_stamp(header), header["pose_xyz_rpy_ue"], header["motion_ue"])
    route = header.get("route_intent")
    if "route_intent" in header:
        route = RouteIntent(*_numbers(route, 4, 25_000.))
    obs = RawObservation(nav, tuple(_read_exact(stream, CAMERA_BYTES) for _ in CAMERA_NAMES), route)
    if obs.sha256 != header["sha256"]:
        raise ValueError("Observation header or pixel body failed SHA-256 verification")
    return obs


def write_reply(stream, reply):
    if not isinstance(reply, ControlReply):
        raise ValueError("Expected a typed simulator controller reply")
    header = _stamp_dict(reply.stamp)
    header.update(status=reply.status, source_sha256=reply.source_sha256, control=reply.control)
    if reply.lease is not None:
        header["lease"]={"expires_s":reply.lease.expires_s,"fallback_status":reply.lease.fallback_status,
                         "fallback_control":reply.lease.fallback_control}
    header["sha256"] = sha256(_canonical(header)).hexdigest()
    _write_header(stream, _REPLY_MAGIC, header)


def read_reply(stream, *, allow_steering=False):
    header = _read_header(stream,_REPLY_MAGIC,_REPLY_KEYS,optional_keys={"lease"})
    if header is None:
        return None
    digest = header.pop("sha256")
    if not _digest(digest) or sha256(_canonical(header)).hexdigest() != digest:
        raise ValueError("Simulator control reply failed SHA-256 verification")
    lease=None
    if "lease" in header:
        body=header["lease"]
        if type(body) is not dict or set(body)!={"expires_s","fallback_status","fallback_control"}:
            raise ValueError("Malformed Slow permission in simulator reply")
        lease=SlowControlLease(**body)
    return ControlReply(_stamp(header),header["source_sha256"],header["status"],header["control"],
                        allow_steering=allow_steering,lease=lease)


def stop_reply(stamp, source_sha256, status):
    if status == "candidate":
        raise ValueError("Simulator stop fallback is not a selected candidate")
    return ControlReply(stamp, source_sha256, status, _STOP)


def resolve_reply(stamp, source_sha256, reply, *, received_s, deadline_s, allow_steering=False):
    """Receiver-side last check before creating a simulated VehicleControl."""
    if not (_real(received_s, 1e12) and _real(deadline_s, 1e12) and 0 <= received_s and 0 <= deadline_s):
        return stop_reply(stamp, source_sha256, "invalid_timing")
    if received_s > deadline_s:
        return stop_reply(stamp, source_sha256, "deadline_expired")
    if not isinstance(reply, ControlReply):
        return stop_reply(stamp, source_sha256, "no_decision")
    if reply.stamp != stamp or reply.source_sha256 != source_sha256:
        return stop_reply(stamp, source_sha256, "stale_frame")
    lease=reply.lease
    if lease is not None and received_s>=lease.expires_s:
        if lease.fallback_control[0]!=0. and allow_steering is not True:
            return stop_reply(stamp,source_sha256,"controller_scope")
        return ControlReply(stamp,source_sha256,lease.fallback_status,lease.fallback_control,
                            allow_steering=allow_steering)
    if reply.control[0]!=0. and allow_steering is not True:
        return stop_reply(stamp,source_sha256,"controller_scope")
    return reply


def _integer(value, maximum):
    return isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value <= maximum


def _real(value, bound):
    return isinstance(value, Real) and not isinstance(value, bool) and -bound <= value <= bound and isfinite(value)


def _numbers(values, count, bound):
    if type(values) not in (list, tuple) or len(values) != count or not all(_real(v, bound) for v in values):
        raise ValueError("Expected finite numeric array of length " + str(count))
    return tuple(float(v) for v in values)


def _digest(value):
    return type(value) is str and fullmatch(r"[a-f0-9]{64}", value) is not None


def _stamp(header):
    return FrameStamp(header["session"], header["frame"], header["us"])


def _stamp_dict(stamp):
    return dict(session=stamp.session, frame=stamp.frame, us=stamp.sim_us)


def _observation_header(packet):
    value = _stamp_dict(packet.stamp)
    value.update(pose_xyz_rpy_ue=packet.navigation.pose_xyz_rpy_ue, motion_ue=packet.navigation.motion_ue,
                 camera_names=CAMERA_NAMES, shape=[len(CAMERA_NAMES), *CAMERA_SHAPE])
    if packet.route_intent is not None:
        intent = packet.route_intent
        value["route_intent"] = (intent.forward_m,intent.left_m,intent.remaining_m,intent.approach_speed_mps)
    return value


def _canonical(header):
    return json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _write_header(stream, magic, header):
    raw = _canonical(header)
    if not 0 < len(raw) <= _MAX_HEADER:
        raise ValueError("Unexpected frame header size")
    _write_all(stream, _PREFIX.pack(magic, len(raw)))
    _write_all(stream, raw)


def _read_header(stream, magic, keys, *, optional_keys=frozenset()):
    result = _read_header_variant(stream,{magic:(keys,optional_keys)})
    return None if result is None else result[1]


def _read_header_variant(stream, variants):
    head = _read_exact(stream,_PREFIX.size,optional=True)
    if head is None:
        return None
    actual,size = _PREFIX.unpack(head)
    if actual not in variants or not 0 < size <= _MAX_HEADER:
        raise ValueError('Unexpected frame type or bounded header length')
    keys,optional_keys = variants[actual]
    try:
        value = json.loads(_read_exact(stream, size).decode("ascii"), object_pairs_hook=_reject_duplicate,
                           parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("Nested wire header exceeds the parser bound") from exc
    if type(value) is not dict or not keys<=set(value)<=keys|optional_keys:
        raise ValueError("Invalid frame header fields")
    return actual,value


def _reject_duplicate(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Unexpected duplicate wire key")
    return result


def _reject_constant(value):
    raise ValueError("Nonfinite wire number " + value)


def _write_all(stream, body):
    view = memoryview(body)
    while view:
        size = stream.write(view)
        if not isinstance(size, int) or not 0 < size <= len(view):
            raise ValueError("Local wire write incomplete")
        view = view[size:]


def _read_exact(stream, n, optional=False):
    first = stream.read(n)
    if type(first) is not bytes or len(first) > n:
        raise ValueError("Invalid local wire read")
    if len(first) == n:
        return first
    if not first and optional:
        return None
    value = bytearray(first)
    while len(value) < n:
        part = stream.read(n - len(value))
        if type(part) is not bytes or not 0 < len(part) <= n - len(value):
            raise ValueError("Truncated local wire frame")
        value.extend(part)
    return bytes(value)
