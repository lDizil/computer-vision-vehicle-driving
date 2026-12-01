"""Deterministic local physics and calibrated rasters for the real frame wire.

This is not CARLA, a road simulator, an official Bench2Drive route, or a
real-time test. The child sees six RGB-camera BGRA rasters and ideal rear-axle
NavFix only. Scene/contact truth stays in this evaluator process.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import cos, degrees, isfinite, pi, remainder, sin, tan
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw

from carla_adapter import HISTORY_TICKS, _S, _build_rig, _ue_transform
from carla_frame_supervisor import FrameSupervisor
from carla_steering import SimulatorSteeringProfile
from carla_wire import (
    CAMERA_MOUNTS, CAMERA_NAMES, CAMERA_SHAPE, FRAME_PERIOD_US, FOV_DEG,
    ControlReply, FrameStamp, NavFix, camera_geometry, pack_sensors, resolve_reply,
)
from hybrid_drive.geometry.rigid import invert_pose


SCENARIOS = ("free-corridor", "pedestrian-crossing")
REAR_AXLE_IN_ACTOR_UE_M = (-1.35, 0., -.2)
OBSERVATION_STRIDE_TICKS = HISTORY_TICKS
MAX_TICKS = 120
START_SPEED_MPS = 8.
GOAL_X_M = 19.
ROAD_HALF_WIDTH_M = 4.
CROSSING_X_M = 13.
CROSSING_TRIGGER_X_M = 2.4
CROSSING_START_Y_M = -4.4
CROSSING_END_Y_M = 4.4
CROSSING_SPEED_MPS = 3.25
PEDESTRIAN_HALF_LENGTH_M = .24
PEDESTRIAN_HALF_WIDTH_M = .28
EGO_HALF_LENGTH_M = 2.25
EGO_HALF_WIDTH_M = .95
EGO_CENTER_FROM_REAR_M = 1.25
MAX_THROTTLE_MPS2 = 2.
MAX_BRAKE_MPS2 = 6.
_DT_S = FRAME_PERIOD_US / 1e6
_BINDING_FAILURES = frozenset(("stale_frame", "invalid_timing", "deadline_expired"))


@dataclass
class _Vehicle:
    x_m: float = 0.
    y_m: float = 0.
    yaw_rad: float = 0.
    speed_mps: float = START_SPEED_MPS
    ax_mps2: float = 0.
    ay_mps2: float = 0.

    @property
    def pose(self):
        return (self.x_m, self.y_m, 0., 0., 0., degrees(self.yaw_rad))

    @property
    def motion(self):
        return (self.speed_mps, 0., self.ax_mps2, self.ay_mps2)


class ReactiveWireWorld:
    def __init__(self, scenario, *, session, rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M,
                 steering_calibration=None, camera_profile="stock", textured_ground=False):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scene: {scenario!r}")
        self._session = FrameStamp(session, 0, 0).session
        self._scenario = scenario
        _, self._rig = _build_rig(rear_axle_in_actor_ue_m,camera_profile)
        self._textured_ground=textured_ground
        self._steering = SimulatorSteeringProfile(*steering_calibration) if steering_calibration is not None else None
        self._ego = _Vehicle()
        self._ticks = 0
        self._pedestrian_y_m = CROSSING_START_Y_M if scenario == "pedestrian-crossing" else None
        self._crossing_trigger_us = None
        self._contact_us = None
        self._offroad_us = None
        self._stationary_ticks = 0
        self._current = None

    @property
    def ticks(self):
        return self._ticks

    @property
    def termination(self):
        if self._contact_us is not None:
            return "contact"
        if self._offroad_us is not None:
            return "out_of_corridor"
        if self._ego.x_m >= GOAL_X_M:
            return "goal"
        if self._ticks >= MAX_TICKS:
            return "time_limit"
        return None

    def observe(self):
        if self._current is not None:
            return self._current
        stamp = FrameStamp(self._session, self._ticks, self._ticks * FRAME_PERIOD_US)
        nav = NavFix(stamp, self._ego.pose, self._ego.motion)
        # Match the worker's UE rear-axle pose and its exact pinhole rig. Geometry
        # below is built in UE (right-positive) but the rig takes MV ego axes.
        ego_from_world = invert_pose(_S @ _ue_transform(nav.pose_xyz_rpy_ue) @ _S)
        scene = self._scene()
        camera_data = {}
        for cal in self._rig:
            bgra = self._render_camera(cal, ego_from_world @ _S, scene)
            camera_data[cal.name] = (stamp.frame, memoryview(bgra).cast("B", shape=CAMERA_SHAPE))
        self._current = pack_sensors(camera_data, session=stamp.session, frame=stamp.frame,
                                     game_time_s=stamp.sim_us / 1e6, navigation=nav)
        return self._current

    def _scene(self):
        if self._pedestrian_y_m is None:
            return _STATIC_OBJECTS
        return (*_STATIC_OBJECTS, *_pedestrian(self._pedestrian_y_m))

    def _render_camera(self, cal, ego_from_ue_world, scene):
        return _raster(cal, ego_from_ue_world, _ROAD, scene, textured_ground=self._textured_ground)

    def apply_reply(self, packet, reply):
        """Hold exactly one source-bound ControlReply for up to ten 50 ms steps."""
        if self.termination is not None:
            raise RuntimeError("The toy episode is terminal")
        current = self.observe()
        if (packet is not current or not isinstance(reply, ControlReply) or reply.stamp != current.stamp
                or reply.source_sha256 != current.sha256):
            raise ValueError("Control is not bound to the current rendered observation")
        steer, throttle, brake = reply.control
        if self._steering is None and steer != 0.:
            raise ValueError("Steering requires the same explicit profile as the worker")
        curvature = 0. if steer == 0. else tan(steer * self._steering.max_wheel_angle_rad) / self._steering.wheelbase_m
        accel = MAX_THROTTLE_MPS2 * throttle - MAX_BRAKE_MPS2 * brake
        start = self._ticks
        for _ in range(OBSERVATION_STRIDE_TICKS):
            self._integrate(accel, curvature)
            self._ticks += 1
            self._sample_scene()
            if self.termination is not None:
                break
        self._current = None
        return self._ticks - start

    def _integrate(self, ax, curvature):
        ego = self._ego
        active_s = min(_DT_S, ego.speed_mps / -ax) if ax < 0. else _DT_S
        arc_m = ego.speed_mps * active_s + .5 * ax * active_s**2
        # Integrate the exact circular arc for this held wheel angle: chord from
        # its midpoint tangent, well-conditioned even when yaw change is tiny.
        d_yaw = arc_m * curvature
        half_turn = d_yaw / 2.
        chord = arc_m if half_turn == 0. else arc_m * sin(half_turn) / half_turn
        ego.x_m += chord * cos(ego.yaw_rad + half_turn)
        ego.y_m += chord * sin(ego.yaw_rad + half_turn)
        ego.yaw_rad = remainder(ego.yaw_rad + d_yaw, 2. * pi)
        ego.speed_mps = max(0., ego.speed_mps + ax * _DT_S)
        ego.ax_mps2 = ax if ego.speed_mps > 0. else max(ax, 0.)
        ego.ay_mps2 = ego.speed_mps**2 * curvature
        if ego.speed_mps == 0.:
            self._stationary_ticks += 1

    def _sample_scene(self):
        ego = self._ego
        t_us = self._ticks * FRAME_PERIOD_US
        if self._pedestrian_y_m is not None:
            if self._crossing_trigger_us is not None:
                self._pedestrian_y_m = min(CROSSING_END_Y_M, self._pedestrian_y_m + CROSSING_SPEED_MPS * _DT_S)
            elif ego.x_m >= CROSSING_TRIGGER_X_M:
                self._crossing_trigger_us = t_us
            if _touches_pedestrian(ego, self._pedestrian_y_m):
                self._contact_us = t_us
        center_y = ego.y_m + EGO_CENTER_FROM_REAR_M * sin(ego.yaw_rad)
        extreme_y = EGO_HALF_LENGTH_M * abs(sin(ego.yaw_rad)) + EGO_HALF_WIDTH_M * abs(cos(ego.yaw_rad))
        if abs(center_y) + extreme_y > ROAD_HALF_WIDTH_M:
            self._offroad_us = t_us

    def metrics(self):
        return {
            "elapsed_us": self._ticks * FRAME_PERIOD_US,
            "progress_m": self._ego.x_m,
            "lateral_y_ue_m": self._ego.y_m,
            "final_speed_mps": self._ego.speed_mps,
            "stationary_duration_us": self._stationary_ticks * FRAME_PERIOD_US,
            "reached_goal": self.termination == "goal",
            "first_contact_us": self._contact_us,
            "crossing_trigger_us": self._crossing_trigger_us,
            "first_corridor_departure_us": self._offroad_us,
            "termination": self.termination,
        }


def run_wire_world(world, *, worker_argv, worker_env=None, worker_cwd=None, startup_budget_s=30.,
                   frame_budget_s=10., can_steer=False, on_capture=None, stderr_file=None):
    """Drive a reactive world with one source-bound supervisor reply per observation."""
    for budget in (startup_budget_s, frame_budget_s):
        if isinstance(budget, bool) or not isfinite(budget) or not 0. < budget <= 300.:
            raise ValueError("Expected finite positive local wall budgets, in seconds")

    def capture():
        packet = world.observe()
        row = _describe(packet)
        if on_capture is not None:
            on_capture(packet)
        return packet, row

    packet, initial = capture()
    observation = initial
    trace = []
    fault = None
    supervisor_kwargs = {} if stderr_file is None else {"stderr_file": stderr_file}
    with FrameSupervisor(worker_argv, allow_steering=can_steer, cwd=worker_cwd, env=worker_env,
                         **supervisor_kwargs) as supervisor:
        while world.termination is None:
            opened = monotonic()
            deadline = opened + (frame_budget_s if trace else startup_budget_s)
            reply = supervisor.exchange(packet, deadline_s=deadline)
            received = monotonic()
            reply = resolve_reply(packet.stamp, packet.sha256, reply, received_s=received,
                                  deadline_s=deadline, allow_steering=can_steer)
            row = {
                "observation": observation,
                "reply": {
                    "source_sha256": reply.source_sha256,
                    "session": reply.stamp.session,
                    "frame": reply.stamp.frame,
                    "sim_us": reply.stamp.sim_us,
                    "status": reply.status,
                    "control": reply.control,
                },
                "exchange_wall_s": received - opened,
                "retired_reason": supervisor.retired_reason,
                "applied_ticks": 0,
                "next_observation": None,
            }
            trace.append(row)
            if supervisor.retired_reason is not None or reply.status in _BINDING_FAILURES:
                fault = supervisor.retired_reason or reply.status
                break
            row["applied_ticks"] = world.apply_reply(packet, reply)
            packet, observation = capture()
            row["next_observation"] = observation

    metrics = world.metrics()
    metrics.update(
        termination="transport_or_binding_failure" if fault is not None else metrics["termination"],
        transport_or_binding_failure=fault,
        success=metrics["reached_goal"] and fault is None,
        applied_candidate_replies=sum(row["applied_ticks"] > 0 and row["reply"]["status"] == "candidate" for row in trace),
        applied_fallback_replies=sum(row["applied_ticks"] > 0 and row["reply"]["status"] != "candidate" for row in trace),
    )
    return {"initial_observation": initial, "trace": trace, "metrics": metrics}


def run_episode(scenario, *, session, worker_argv, worker_env=None, worker_cwd=None,
                startup_budget_s=30., frame_budget_s=10., rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M,
                steering_calibration=None, on_capture=None, stderr_file=None,
                camera_profile="stock", textured_ground=False):
    """Run a fresh real FrameSupervisor with caller-owned worker argv, env and factory.

    on_capture, if supplied, is evaluator-only and receives each RawObservation
    outside the wall budget. Terminal captures are verified locally, not sent.
    """
    axle = tuple(rear_axle_in_actor_ue_m)
    calibration = None if steering_calibration is None else tuple(steering_calibration)
    world = ReactiveWireWorld(scenario, session=session, rear_axle_in_actor_ue_m=axle,
                              steering_calibration=calibration,camera_profile=camera_profile,
                              textured_ground=textured_ground)
    execution = run_wire_world(
        world, worker_argv=worker_argv, worker_env=worker_env, worker_cwd=worker_cwd,
        startup_budget_s=startup_budget_s, frame_budget_s=frame_budget_s,
        can_steer=calibration is not None, on_capture=on_capture, stderr_file=stderr_file,
    )
    return {
        "schema": "mv-synthetic-reactive-frame-wire-v1",
        "scope": "20 Hz deterministic toy world with real local frame wire; not CARLA or an official route",
        "scenario": scenario,
        "session": session,
        "config": {
            "physics_tick_us": FRAME_PERIOD_US,
            "observation_stride_ticks": OBSERVATION_STRIDE_TICKS,
            "observation_period_us": OBSERVATION_STRIDE_TICKS * FRAME_PERIOD_US,
            "max_ticks": MAX_TICKS,
            "goal_x_m": GOAL_X_M,
            "start_speed_mps": START_SPEED_MPS,
            "first_reply_policy": "apply_worker_warmup_brake",
            "navigation": "ideal_toy_rear_axle_NavFix",
            "camera_names": CAMERA_NAMES,
            "camera_mounts_actor_ue": CAMERA_MOUNTS,
            "camera_shape": CAMERA_SHAPE,
            "camera_fov_deg": FOV_DEG,
            "camera_profile": camera_profile,
            "camera_geometry": camera_geometry(camera_profile),
            "textured_ground": textured_ground,
            "rear_axle_in_actor_ue_m": axle,
            "steering_calibration": calibration,
            "max_throttle_mps2": MAX_THROTTLE_MPS2,
            "max_brake_mps2": MAX_BRAKE_MPS2,
            "startup_budget_s": startup_budget_s,
            "frame_budget_s": frame_budget_s,
            "contact_sampling": "oriented footprint overlap sampled every 50 ms",
            "road_half_width_m": ROAD_HALF_WIDTH_M,
            "ego_footprint_m": {"rear_overhang": EGO_HALF_LENGTH_M - EGO_CENTER_FROM_REAR_M,
                                 "front_from_rear_axle": EGO_CENTER_FROM_REAR_M + EGO_HALF_LENGTH_M,
                                 "half_width": EGO_HALF_WIDTH_M},
            "pedestrian": {
                "crossing_x_m": CROSSING_X_M, "trigger_rear_axle_x_m": CROSSING_TRIGGER_X_M,
                "start_y_ue_m": CROSSING_START_Y_M, "end_y_ue_m": CROSSING_END_Y_M,
                "speed_mps": CROSSING_SPEED_MPS, "half_length_m": PEDESTRIAN_HALF_LENGTH_M,
                "half_width_m": PEDESTRIAN_HALF_WIDTH_M,
            } if scenario == "pedestrian-crossing" else None,
        },
        **execution,
    }


def compare_control_effect(left, right):
    """Find a common observation where applied commands yield different next pixels.

    Raw wire digests also bind session, clock and navigation. Pixel-only hashes
    are compared independently, and contact-truncated times are not comparable.
    """
    if left["scenario"] != right["scenario"] or not _same_capture(left["initial_observation"], right["initial_observation"]):
        raise ValueError("Arms did not start in the same scene, state and six camera images")
    budget_keys = {"startup_budget_s", "frame_budget_s"}
    physics_config = lambda run: {key: value for key, value in run["config"].items() if key not in budget_keys}
    if physics_config(left) != physics_config(right):
        raise ValueError("Arms use different world or actuator settings")
    for a, b in zip(left["trace"], right["trace"]):
        if not (a["applied_ticks"] and b["applied_ticks"]):
            break
        if not _same_capture(a["observation"], b["observation"]):
            raise ValueError("Observation diverged before any difference in applied control")
        if a["reply"]["control"] == b["reply"]["control"]:
            continue
        after_a, after_b = a["next_observation"], b["next_observation"]
        same_clock = after_a["sim_us"] == after_b["sim_us"]
        changed_cameras = [
            name for name in CAMERA_NAMES
            if same_clock and after_a["camera_sha256"][name] != after_b["camera_sha256"][name]
        ]
        different_position = same_clock and after_a["pose_xyz_rpy_ue"][:3] != after_b["pose_xyz_rpy_ue"][:3]
        return {
            "equal_start": True,
            "first_control_difference_us": a["observation"]["sim_us"],
            "shared_source": a["observation"],
            "applied_controls_ue": [a["reply"]["control"], b["reply"]["control"]],
            "same_next_clock": same_clock,
            "next_us": [after_a["sim_us"], after_b["sim_us"]],
            "next_pose_xyz_rpy_ue": [after_a["pose_xyz_rpy_ue"], after_b["pose_xyz_rpy_ue"]],
            "next_pixel_sha256": [after_a["pixel_sha256"], after_b["pixel_sha256"]],
            "next_wire_sha256": [after_a["source_sha256"], after_b["source_sha256"]],
            "changed_cameras": changed_cameras,
            "control_effect_proved": different_position and bool(changed_cameras),
        }
    return {"equal_start": True, "first_control_difference_us": None, "control_effect_proved": False}


def _same_capture(a, b):
    return all(a[key] == b[key] for key in ("frame", "sim_us", "pose_xyz_rpy_ue", "motion_ue", "pixel_sha256"))


def _describe(packet):
    pixel_hashes = {name: sha256(raw).hexdigest() for name, raw in zip(CAMERA_NAMES, packet.bgra, strict=True)}
    return {
        "session": packet.stamp.session,
        "frame": packet.stamp.frame,
        "sim_us": packet.stamp.sim_us,
        "pose_xyz_rpy_ue": packet.navigation.pose_xyz_rpy_ue,
        "motion_ue": packet.navigation.motion_ue,
        "source_sha256": packet.sha256,
        "camera_sha256": pixel_hashes,
        "pixel_sha256": sha256(bytes.fromhex("".join(pixel_hashes.values()))).hexdigest(),
    }


def _touches_pedestrian(ego, y):
    return _touches_footprint(ego, CROSSING_X_M, y, PEDESTRIAN_HALF_LENGTH_M, PEDESTRIAN_HALF_WIDTH_M)


def _touches_footprint(ego, x, y, pw, ph):
    c, s = cos(ego.yaw_rad), sin(ego.yaw_rad)
    dx = x - (ego.x_m + EGO_CENTER_FROM_REAR_M * c)
    dy = y - (ego.y_m + EGO_CENTER_FROM_REAR_M * s)
    ew, eh = EGO_HALF_LENGTH_M, EGO_HALF_WIDTH_M
    ac, ass = abs(c), abs(s)
    return (abs(dx) <= pw + ew * ac + eh * ass
            and abs(dy) <= ph + ew * ass + eh * ac
            and abs(dx * c + dy * s) <= ew + pw * ac + ph * ass
            and abs(-dx * s + dy * c) <= eh + pw * ass + ph * ac)


def _quad(x0, x1, y0, y1, z=0.):
    return np.array(((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)))


def _box(x, y, length, width, height, rgb, z=0.):
    bottom = _quad(x - length / 2., x + length / 2., y - width / 2., y + width / 2., z)
    top = bottom + [0., 0., height]
    yield top, rgb
    for i, shade in enumerate((.76, .9, .8, .97)):
        j = (i + 1) % 4
        yield np.stack((bottom[i], bottom[j], top[j], top[i])), tuple(round(v * shade) for v in rgb)


def _pedestrian(y):
    x = CROSSING_X_M
    yield from _box(x, y - .12, .32, .19, .77, (52, 59, 82))
    yield from _box(x, y + .12, .32, .19, .77, (52, 59, 82))
    yield from _box(x, y, .43, .46, .62, (185, 90, 43), .72)
    yield from _box(x, y, .27, .29, .30, (180, 138, 106), 1.32)


_ROAD = (
    (_quad(-45., 80., -4.0, 4.0), (63, 66, 68)),
    (_quad(-45., 80., -5., -4.0, .04), (148, 143, 133)),
    (_quad(-45., 80., 4.0, 5., .04), (148, 143, 133)),
    (_quad(-45., 80., -3.72, -3.65, .006), (223, 219, 201)),
    (_quad(-45., 80., 3.65, 3.72, .006), (223, 219, 201)),
    *((_quad(11.9, 14.1, y, y + .25, .008), (183, 180, 166)) for y in np.arange(-3.4, 3.5, .55)),
    *((_quad(x, x + 1.05, -.042, .042, .005), (186, 168, 111))
      for x in range(-40, 77, 4) if not 9 <= x <= 16),
)
_STATIC_OBJECTS = (
    *_box(13.7, -6.5, 4.2, 1.95, 1.55, (112, 121, 145)),
    *_box(-4., 6., 4.25, 1.9, 1.54, (136, 91, 72)),
    *_box(20., -11., 8.7, 3.3, 5.6, (196, 180, 159)),
    *_box(3., 11.5, 7.6, 3.2, 7.6, (163, 149, 139)),
    *_box(-7., -10.6, 6.7, 3.0, 5.7, (166, 145, 123)),
    *(_face for x in (-7.3, 5.9, 18.6, 27.1, 38.4)
      for _face in _box(x, 4.77, .12, .12, 1.8, (117, 129, 128))),
    *(_face for x in (-3.9, 9.5, 26.4, 34.8)
      for _face in _box(x, -4.78, .12, .12, 1.8, (122, 129, 133))),
)


def _raster(cal,ego_from_ue_world,ground,objects,*,textured_ground=False):
    im = Image.new("RGBA", (cal.width, cal.height), (138, 167, 187, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, cal.height // 2, cal.width, cal.height), fill=(113, 120, 103, 255))
    transform = cal.ego_to_camera @ ego_from_ue_world
    for i,(vertices,rgb) in enumerate(ground):
        projected=_project(vertices,transform,cal)
        if projected is not None:
            if i==0 and textured_ground:
                _paste_asphalt(im,cal,transform,projected[1])
            else:
                draw.polygon(projected[1],fill=(*rgb,255))
    layers = []
    for vertices, rgb in objects:
        projected = _project(vertices, transform, cal)
        if projected is not None:
            layers.append((*projected, rgb))
    for _, polygon, rgb in sorted(layers, key=lambda face: face[0], reverse=True):
        draw.polygon(polygon, fill=(*rgb, 255))
    return im.tobytes("raw", "BGRA")


@lru_cache(maxsize=1)
def _asphalt():
    import cv2

    # Static world-space grain, the same whether an actor is present or not.
    rng=np.random.default_rng(20261201)
    variation=rng.integers(-23,24,size=(200,3125),dtype=np.int16)
    mixed=cv2.GaussianBlur(variation.astype(np.float32),(3,3),.52)
    colour=np.round(np.array([63,66,68])[None,None,:]+mixed[:,:,None]).clip(0,255).astype(np.uint8)
    return colour


def _paste_asphalt(image,cal,transform,polygon):
    import cv2

    plane=np.array(((.04,0.,-45.),(0.,.04,-4.),(0.,0.,1.)))
    pixel_from_texture=cal.intrinsic@transform[:3,[0,1,3]]@plane
    texture=cv2.warpPerspective(_asphalt(),pixel_from_texture,(cal.width,cal.height),
                                borderMode=cv2.BORDER_CONSTANT,borderValue=(63,66,68))
    mask=Image.new("L",image.size,0)
    ImageDraw.Draw(mask).polygon(polygon,fill=255)
    image.paste(Image.fromarray(texture).convert("RGBA"),mask=mask)


def _project(vertices, transform, cal):
    points = vertices @ transform[:3, :3].T + transform[:3, 3]
    clipped = []
    previous = points[-1]
    near = cal.near_m
    for point in points:
        previous_visible, visible = previous[2] >= near, point[2] >= near
        if previous_visible != visible:
            clipped.append(previous + (point - previous) * ((near - previous[2]) / (point[2] - previous[2])))
        if visible:
            clipped.append(point)
        previous = point
    if len(clipped) < 3:
        return None
    xyz = np.asarray(clipped)
    uv = xyz @ cal.intrinsic[:2].T / xyz[:, 2:3]
    return float(xyz[:, 2].mean()), [tuple(row) for row in uv.tolist()]
