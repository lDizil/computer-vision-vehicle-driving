"""CARLA/Bench2Drive sensor and command seam; no CARLA client or actor access."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import atan2, cos, radians, sin, tan
from re import fullmatch

import numpy as np
from PIL import Image

from carla_steering import SimulatorSteeringProfile, request_steering
from carla_wire import (
    CAMERA_NAMES, CAMERA_SHAPE, HEIGHT, WIDTH, camera_geometry,
    ControlReply, FrameStamp, RawObservation, matches_fixed_tick_grid, stop_reply,
)
from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView, TimingBasis
from hybrid_drive.geometry.camera import CameraCalibration
from hybrid_drive.geometry.rigid import invert_pose, matrix
from hybrid_drive.safety.arbiter import ArbitrationDecision
from hybrid_drive.safety.kinematics import KinematicLimits, check_kinematics
from hybrid_drive.safety.selection import DecisionStatus, TrajectoryDecision


HISTORY_TICKS = 10
LOW_SIZE = (384, 216)
_S = np.diag((1., -1., 1., 1.))
_O = np.array(((0., 1., 0., 0.), (0., 0., -1., 0.), (1., 0., 0., 0.), (0., 0., 0., 1.)))


@dataclass(frozen=True, eq=False)
class SensorObservation:
    stamp: FrameStamp
    source_sha256: str
    high: CameraSnapshot
    low: CameraSnapshot

    def __post_init__(self):
        if not isinstance(self.stamp, FrameStamp) or not _hex_digest(self.source_sha256):
            raise ValueError("Missing model observation source binding")
        for snapshot, (w, h) in ((self.high, (WIDTH, HEIGHT)), (self.low, LOW_SIZE)):
            if (not isinstance(snapshot, CameraSnapshot) or snapshot.snapshot_id != _snapshot_id(self.stamp)
                    or snapshot.ref_time_us != self.stamp.sim_us or snapshot.timing is not TimingBasis.SOURCE_ASSOCIATION
                    or tuple((v.calibration.name, v.calibration.width, v.calibration.height) for v in snapshot.views)
                    != tuple((name, w, h) for name in CAMERA_NAMES)):
                raise ValueError("Model view bundle not associated to the declared frame")
        if (self.high.rig_id != self.low.rig_id or self.high.motion != self.low.motion
                or not np.array_equal(self.high.ego_to_world, self.low.ego_to_world)):
            raise ValueError("Resized image bundle changed its calibration identity or pose")


@dataclass(frozen=True)
class ObservationPair:
    current: SensorObservation
    previous: SensorObservation | None


@dataclass(frozen=True)
class BoundDecision:
    stamp: FrameStamp
    source_sha256: str
    low_snapshot_sha256: str
    decision: ArbitrationDecision

    def __post_init__(self):
        if (not isinstance(self.stamp, FrameStamp) or not _hex_digest(self.source_sha256)
                or not _hex_digest(self.low_snapshot_sha256) or not isinstance(self.decision, ArbitrationDecision)):
            raise ValueError("Expected a concrete arbitral result bound to a model observation")

    @classmethod
    def for_frame(cls, frame: SensorObservation, decision: ArbitrationDecision) -> BoundDecision:
        return cls(frame.stamp, frame.source_sha256, frame.low.content_sha256, decision)


class SensorHistory:
    """One physical simulator session; 20 Hz clock frame increments and 0.5 s pairs."""

    def __init__(self, *, session: str, rear_axle_in_actor_ue_m, pinhole_verified: bool, camera_profile: str="stock"):
        if pinhole_verified is not True:
            raise ValueError("Confirm a pinhole/rectified RGB profile before exposing its nominal calibration")
        self._session = FrameStamp(session, 0, 0).session
        self._rig_id, self._rig = _build_rig(rear_axle_in_actor_ue_m,camera_profile)
        self._first = None
        self._last_frame = None
        self._by_frame = {}

    def accept(self, packet: RawObservation) -> ObservationPair:
        if not isinstance(packet, RawObservation) or packet.stamp.session != self._session:
            raise ValueError("Do not mix observations from different CARLA sessions")
        stamp = packet.stamp
        if self._last_frame is not None and stamp.frame <= self._last_frame:
            raise ValueError("Duplicate or out-of-order CARLA frame")
        if self._first is not None:
            if not matches_fixed_tick_grid(self._first, stamp):
                raise ValueError("Frame number and game clock disagree at fixed 20 Hz")
        previous = self._by_frame.get(stamp.frame - HISTORY_TICKS)
        current = _snapshot_pair(packet, self._rig, self._rig_id)
        self._by_frame = {
            n: capture for n, capture in self._by_frame.items() if stamp.frame - HISTORY_TICKS < n
        }
        self._by_frame[stamp.frame] = current
        self._last_frame = stamp.frame
        if self._first is None:
            self._first = stamp
        return ObservationPair(current, previous)


def translate_control(current: SensorObservation, expected_plan: CandidateSet | None,
                      bound: BoundDecision | None, *, opened_s: float, now_s: float, deadline_s: float,
                      limits: KinematicLimits, steering_profile: SimulatorSteeringProfile | None = None,
                      allow_calibrated_zero_speed=False) -> ControlReply:
    """Issue one normalized command, nowhere outside the simulated loop.

    The caller supplies the active candidate set and trusted monotonic window.
    Nothing is applied to a vehicle if this function cannot verify the binding.
    Its non-candidate signal carries a fixed brake command for the test stand only.
    """
    if not isinstance(current, SensorObservation) or not isinstance(limits, KinematicLimits):
        raise ValueError("Expected a current sensor observation and pinned kinematic limits")

    def stop(status):
        return stop_reply(current.stamp, current.source_sha256, status)

    try:
        opened, now, deadline = tuple(finite_real(v, "monotonic time") for v in (opened_s, now_s, deadline_s))
    except ValueError:
        return stop("invalid_timing")
    if not 0 <= opened <= now or deadline < opened:
        return stop("invalid_timing")
    if now > deadline:
        return stop("deadline_expired")
    if not isinstance(bound, BoundDecision) or not isinstance(expected_plan, CandidateSet):
        return stop("no_decision")
    if (bound.stamp != current.stamp or bound.source_sha256 != current.source_sha256
            or bound.low_snapshot_sha256 != current.low.content_sha256):
        return stop("stale_frame")
    decision = bound.decision
    try:
        decision_at = finite_real(decision.decided_at_monotonic_s, "decision monotonic time")
    except ValueError:
        return stop("invalid_timing")
    if not opened <= decision_at <= now:
        return stop("invalid_timing")
    if not _plan_matches_observation(expected_plan, current.low):
        return stop("stale_plan")
    selection = decision.selection
    if (not isinstance(selection, TrajectoryDecision) or not isinstance(selection.plan, CandidateSet)
            or selection.plan.candidates_hash != expected_plan.candidates_hash
            or decision.simulation_time_s != expected_plan.t_ref_s):
        return stop("stale_plan")
    if selection.status is not DecisionStatus.CANDIDATE:
        return stop("inadmissible")
    candidate = next((x for x in expected_plan.candidates if x.candidate_id == selection.candidate_id), None)
    assessments = [x for x in selection.assessments if x.candidate_id == selection.candidate_id]
    if (candidate is None or len(assessments) != 1 or assessments[0].vetoed
            or not assessments[0].report.within_limits):
        return stop("inadmissible")
    trajectory, motion = candidate.trajectory, current.low.motion
    if (motion is None or trajectory.interval_s != selection.trajectory.interval_s
            or not np.array_equal(selection.trajectory.poses, trajectory.poses)
            or not check_kinematics(trajectory, motion, limits).within_limits):
        return stop("inadmissible")
    command = _longitudinal_command(trajectory, motion)
    if steering_profile is not None and not isinstance(steering_profile, SimulatorSteeringProfile):
        return stop("controller_scope")
    if command is None and steering_profile is not None:
        steering = request_steering(trajectory,motion,steering_profile,
                                    allow_calibrated_zero_speed=allow_calibrated_zero_speed)
        if steering is not None:
            effort = _longitudinal_effort(steering.first_interval_arc_m, motion, trajectory.interval_s, slack=1e-8)
            if effort is not None:
                command = (steering.ue_steer, *effort)
    if command is None:
        return stop("controller_scope")
    return ControlReply(current.stamp, current.source_sha256, "candidate", command,
                        allow_steering=steering_profile is not None)


def _plan_matches_observation(plan, snapshot):
    if plan.snapshot_id != snapshot.snapshot_id or plan.t_ref_s != snapshot.ref_time_us / 1e6:
        return False
    transform = snapshot.ego_to_world
    x, y = float(transform[0, 3]), float(transform[1, 3])
    heading = atan2(transform[1, 0], transform[0, 0])
    expected = plan.reference_pose
    rotation_error = atan2(sin(expected.heading - heading), cos(expected.heading - heading))
    return abs(expected.x - x) <= 1e-8 and abs(expected.y - y) <= 1e-8 and abs(rotation_error) <= 1e-8


def _longitudinal_command(trajectory, motion):
    poses, dt = trajectory.poses, trajectory.interval_s
    if (not .05 <= dt <= 1. or motion.vx_mps < 0 or abs(motion.vy_mps) > .25
            or np.any(np.abs(poses[:, 1:]) > 1e-8)
            or poses[0, 0] < 0 or np.any(np.diff(poses[:, 0]) < -1e-8)):
        return None
    effort = _longitudinal_effort(float(poses[0, 0]), motion, dt, slack=1e-8)
    return None if effort is None else (0., *effort)


def _longitudinal_effort(distance, motion, dt, *, slack):
    acceleration = 2. * (distance - dt * motion.vx_mps) / dt**2
    # Bench2Drive gains must be measured on its ego vehicle; these are prototype gains.
    if not -6. - slack <= acceleration <= 2. + slack:
        return None
    if abs(acceleration) <= 1e-8:
        return (0., 0.)
    if acceleration > 0:
        return (min(acceleration / 2., 1.), 0.)
    return (0., min(-acceleration / 6., 1.))


def nonexpanding_slow_control(proposed, fast):
    """For a straight held step, independent permission is needed to add thrust or release brake.

    This is relative actuator demand, not measured free space or a prediction
    of stopping distance on another vehicle. Both inputs must issue from the
    same validated observation; a lack of a baseline does not grant permission.
    """
    if (proposed.status!='candidate' or fast.status!='candidate'
            or (proposed.stamp,proposed.source_sha256)!=(fast.stamp,fast.source_sha256)):
        return False
    steer,throttle,brake=proposed.control
    old_steer,old_throttle,old_brake=fast.control
    return steer==old_steer==0. and throttle<=old_throttle and brake>=old_brake


def _snapshot_pair(packet, rig, rig_id):
    stamp = packet.stamp
    ego_to_world = _S @ _ue_transform(packet.navigation.pose_xyz_rpy_ue) @ _S
    vx, vy, ax, ay = packet.navigation.motion_ue
    motion = EgoMotion(vx, -vy, ax, -ay)
    high, low = [], []
    for direction, calib, raw in zip(SURROUND_ORDER, rig, packet.bgra, strict=True):
        bgra = np.frombuffer(raw, dtype=np.uint8).reshape(CAMERA_SHAPE)
        rgb = np.ascontiguousarray(bgra[..., 2::-1])
        # The wrapper only exposes an associated frame ID, not per-camera exposure times.
        high.append(SurroundView(direction, calib, rgb))
        tiny = Image.fromarray(rgb).resize(LOW_SIZE, Image.Resampling.LANCZOS)
        low.append(SurroundView(direction, calib.resized(*LOW_SIZE), np.asarray(tiny)))
    args = (_snapshot_id(stamp), stamp.sim_us, ego_to_world, motion)
    high_snapshot = CameraSnapshot(*args, high, rig_id=rig_id)
    low_snapshot = CameraSnapshot(*args, low, rig_id=rig_id)
    return SensorObservation(stamp, packet.sha256, high_snapshot, low_snapshot)


def _build_rig(rear_axle_in_actor_ue_m,profile="stock"):
    rear_from_actor = np.eye(4)
    rear_offset = matrix(rear_axle_in_actor_ue_m, (3,), "rear axle in actor frame")
    if np.any(np.abs(rear_offset) > 3.):
        raise ValueError("Rear-axle rig offset outside the declared passenger vehicle scope")
    rear_from_actor[:3, 3] = -rear_offset
    layout=camera_geometry(profile)
    result = []
    for name, (x,y,z,yaw,pitch,fov) in zip(CAMERA_NAMES,layout,strict=True):
        focal=WIDTH/(2.*tan(radians(fov)/2.))
        k=((focal,0.,WIDTH/2.),(0.,focal,HEIGHT/2.),(0.,0.,1.))
        rear_from_camera = rear_from_actor @ _ue_transform((x,y,z,0.,pitch,yaw))
        e2c = _O @ invert_pose(rear_from_camera) @ _S
        result.append(CameraCalibration(name, WIDTH, HEIGHT, k, e2c))
    identity=rear_offset.astype(">f8").tobytes()
    if profile!="stock":
        identity+=profile.encode("ascii")+np.asarray(layout,dtype=">f8").tobytes()
    rig_key=sha256(identity).hexdigest()[:16]
    return f"carla-0915-b2d-six-{rig_key}",tuple(result)


def _ue_transform(pose_xyz_rpy):
    x, y, z, roll, pitch, yaw = pose_xyz_rpy
    r, p, y_angle = radians(roll), radians(pitch), radians(yaw)
    cr, cp, cy, sr, sp, sy = cos(r), cos(p), cos(y_angle), sin(r), sin(p), sin(y_angle)
    return np.array((
        (cp*cy, cy*sp*sr - sy*cr, -cy*sp*cr - sy*sr, x),
        (cp*sy, sy*sp*sr + cy*cr, -sy*sp*cr + cy*sr, y),
        (sp, -cp*sr, cp*cr, z),
        (0., 0., 0., 1.),
    ))


def _snapshot_id(stamp):
    return f"carla.{stamp.session}.{stamp.frame}"


def _hex_digest(value):
    return type(value) is str and fullmatch(r"[a-f0-9]{64}", value) is not None
