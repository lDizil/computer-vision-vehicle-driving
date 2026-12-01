"""Matched occluded exits of a deterministic 20 Hz toy world, not a CARLA result."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from carla_adapter import _S, _ue_transform
from carla_wire import CAMERA_NAMES, CAMERA_SHAPE, FRAME_PERIOD_US, camera_geometry
from hybrid_drive.geometry.rigid import invert_pose
from reactive_box_raster import Box, CameraRays
from reactive_wire_world import (
    EGO_CENTER_FROM_REAR_M, EGO_HALF_LENGTH_M, EGO_HALF_WIDTH_M, GOAL_X_M, MAX_BRAKE_MPS2, MAX_THROTTLE_MPS2,
    OBSERVATION_STRIDE_TICKS, REAR_AXLE_IN_ACTOR_UE_M, ROAD_HALF_WIDTH_M, START_SPEED_MPS,
    ReactiveWireWorld, _ROAD, _quad, _raster, _touches_footprint, run_wire_world,
)


OCCLUSION_BRANCHES = ("occluded-exit", "occluded-hold", "clear-exit")
APPROACH_PROFILES = ("short", "long")
VAN_LO = (8., -4.05, 0.)
VAN_HI = (13.45, -1.60, 2.65)
CLEAR_VAN_Y_OFFSET_M = -6.375
PEDESTRIAN_X_M = 14.8
PEDESTRIAN_START_Y_M = -3.45
PEDESTRIAN_END_Y_M = 4.55
PEDESTRIAN_SPEED_MPS = 2.65
PEDESTRIAN_HALF_LENGTH_M = .24
PEDESTRIAN_HALF_WIDTH_M = .28
START_EXIT_TICK = 23
SHORT_DEADLINE_TICK = 170
LONG_OFFSET_M = 22.5
LONG_OFFSET_TICKS = 90
_DT = FRAME_PERIOD_US / 1e6


@dataclass(frozen=True)
class Approach:
    dx: float
    exit_tick: int
    deadline_ticks: int


_APPROACH = {
    "short": Approach(0., START_EXIT_TICK, SHORT_DEADLINE_TICK),
    "long": Approach(LONG_OFFSET_M, START_EXIT_TICK + LONG_OFFSET_TICKS, SHORT_DEADLINE_TICK + LONG_OFFSET_TICKS),
}


class OcclusionWireWorld(ReactiveWireWorld):
    def __init__(self, branch, *, session, approach="long", camera_profile="stock", textured_ground=True,
                 rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M, steering_calibration=None):
        if branch not in OCCLUSION_BRANCHES or approach not in _APPROACH:
            raise ValueError("Unknown occlusion branch or approach")
        super().__init__("free-corridor", session=session, camera_profile=camera_profile,
                         textured_ground=textured_ground, rear_axle_in_actor_ue_m=rear_axle_in_actor_ue_m,
                         steering_calibration=steering_calibration)
        self._approach = _APPROACH[approach]
        self._is_exit = branch != "occluded-hold"
        self._person_x = PEDESTRIAN_X_M + self._approach.dx
        self._person_y = PEDESTRIAN_START_Y_M
        self._is_occluded = branch != "clear-exit"
        self._van = _van(self._approach.dx, not self._is_occluded)
        self._road = _road(self._approach.dx)
        self._contact_body = None
        self._left_hidden_side_us = None
        self._first_visible_us = None
        self._first_visibility_cameras = ()
        self._first_observed_visible_us = None
        self._first_observed_visibility_cameras = ()
        self._sample_visibility()

    @property
    def termination(self):
        if self._contact_us is not None:
            return "contact"
        if self._offroad_us is not None:
            return "out_of_corridor"
        if self._ego.x_m >= GOAL_X_M + self._approach.dx:
            return "goal"
        if self._ticks >= self._approach.deadline_ticks:
            return "time_limit"
        return None

    def _scene(self):
        return _person(self._person_x, self._person_y)

    def _render_camera(self, cal, ego_from_ue_world, scene):
        rays = CameraRays(cal, cal.ego_to_camera @ ego_from_ue_world)
        raw = _raster(cal, ego_from_ue_world, self._road, (), textured_ground=self._textured_ground)
        bgra = np.frombuffer(raw, dtype=np.uint8).copy().reshape(CAMERA_SHAPE)
        rays.draw_van(bgra, self._van)
        if rays.person_layer(self._van, scene, bgra=bgra):
            t_us = self._ticks * FRAME_PERIOD_US
            if self._first_observed_visible_us is None:
                self._first_observed_visible_us = t_us
            if self._first_observed_visible_us == t_us:
                self._first_observed_visibility_cameras += (cal.name,)
        return bgra.reshape(-1)

    def _sample_scene(self):
        super()._sample_scene()
        t_us = self._ticks * FRAME_PERIOD_US
        if self._is_exit and self._ticks >= self._approach.exit_tick:
            if self._crossing_trigger_us is None:
                self._crossing_trigger_us = t_us
            self._person_y = min(PEDESTRIAN_END_Y_M, PEDESTRIAN_START_Y_M + PEDESTRIAN_SPEED_MPS
                                 * (self._ticks - self._approach.exit_tick) * _DT)
            if (self._is_occluded and self._left_hidden_side_us is None
                    and self._person_y + PEDESTRIAN_HALF_WIDTH_M > self._van.hi[1]):
                self._left_hidden_side_us = t_us
        if _touches_footprint(self._ego, self._person_x, self._person_y, PEDESTRIAN_HALF_LENGTH_M, PEDESTRIAN_HALF_WIDTH_M):
            self._contact_us, self._contact_body = t_us, "pedestrian"
        elif _touches_van(self._ego, self._van):
            self._contact_us, self._contact_body = t_us, "parked_van"
        self._sample_visibility()

    def _sample_visibility(self):
        if self._first_visible_us is not None:
            return
        transform = invert_pose(_S @ _ue_transform(self._ego.pose) @ _S) @ _S
        scene = self._scene()
        cameras = tuple(cal.name for cal in self._rig
                        if CameraRays(cal, cal.ego_to_camera @ transform).person_layer(self._van, scene))
        if cameras:
            self._first_visible_us = self._ticks * FRAME_PERIOD_US
            self._first_visibility_cameras = cameras

    def metrics(self):
        return {
            **super().metrics(),
            "deadline_us": self._approach.deadline_ticks * FRAME_PERIOD_US,
            "first_visible_us": self._first_visible_us,
            "first_visibility_cameras": self._first_visibility_cameras,
            "first_observed_visible_us": self._first_observed_visible_us,
            "first_observed_visibility_cameras": self._first_observed_visibility_cameras,
            "actor_reached_inner_van_edge_us": self._left_hidden_side_us,
            "first_contact_body": self._contact_body,
        }


def run_occlusion_episode(branch, *, session, approach="long", camera_profile="stock", textured_ground=True,
                          rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M, steering_calibration=None, **wire_options):
    world = OcclusionWireWorld(branch, session=session, approach=approach, camera_profile=camera_profile,
                               textured_ground=textured_ground, rear_axle_in_actor_ue_m=rear_axle_in_actor_ue_m,
                               steering_calibration=steering_calibration)
    geometry = _APPROACH[approach]
    return {
        "schema": "mv-synthetic-reactive-occlusion-wire-v1",
        "scope": "20 Hz deterministic toy world with real local frame wire; not CARLA or an official route",
        "branch": branch,
        "approach": approach,
        "session": session,
        "config": {
            "physics_tick_us": FRAME_PERIOD_US, "observation_stride_ticks": OBSERVATION_STRIDE_TICKS,
            "max_ticks": geometry.deadline_ticks, "goal_x_m": GOAL_X_M + geometry.dx,
            "start_speed_mps": START_SPEED_MPS, "rear_axle_in_actor_ue_m": rear_axle_in_actor_ue_m,
            "camera_profile": camera_profile, "camera_geometry": camera_geometry(camera_profile),
            "camera_names": CAMERA_NAMES, "camera_shape": CAMERA_SHAPE, "textured_ground": textured_ground,
            "road_half_width_m": ROAD_HALF_WIDTH_M, "steering_calibration": steering_calibration,
            "max_acceleration_mps2": MAX_THROTTLE_MPS2, "max_deceleration_mps2": MAX_BRAKE_MPS2,
            "ego_footprint_m": {"front_from_rear_axle": EGO_CENTER_FROM_REAR_M + EGO_HALF_LENGTH_M,
                                "half_width": EGO_HALF_WIDTH_M},
            "van_bounds_xyz_m": (world._van.lo, world._van.hi),
            "pedestrian_x_m": world._person_x, "pedestrian_start_y_m": PEDESTRIAN_START_Y_M,
            "pedestrian_end_y_m": PEDESTRIAN_END_Y_M, "pedestrian_speed_mps": PEDESTRIAN_SPEED_MPS,
            "pedestrian_half_footprint_m": (PEDESTRIAN_HALF_LENGTH_M, PEDESTRIAN_HALF_WIDTH_M),
            "paired_fork_us": geometry.exit_tick * FRAME_PERIOD_US,
        },
        **run_wire_world(world, can_steer=steering_calibration is not None, **wire_options),
    }


def _van(dx, clear):
    dy = CLEAR_VAN_Y_OFFSET_M if clear else 0.
    return Box((VAN_LO[0] + dx, VAN_LO[1] + dy, VAN_LO[2]), (VAN_HI[0] + dx, VAN_HI[1] + dy, VAN_HI[2]))


def _touches_van(ego, box):
    x0, y0, _ = box.lo
    x1, y1, _ = box.hi
    return _touches_footprint(ego, (x0 + x1) / 2., (y0 + y1) / 2., (x1 - x0) / 2., (y1 - y0) / 2.)


@lru_cache(maxsize=2)
def _road(dx):
    # Reuse the stock asphalt/curbs; move the crosswalk with the approach.
    x = PEDESTRIAN_X_M + dx
    return (*_ROAD[:5],
            *((_quad(x - 1.1, x + 1.1, y, y + .25, .008), (183, 180, 166))
              for y in np.arange(-3.4, 3.5, .55)),
            *((_quad(a, a + 1.05, -.042, .042, .005), (186, 168, 111))
              for a in range(-40, 77, 4) if not x - 4. <= a <= x + 3.))


def _person(x, y):
    def part(y0, hw, hl, low, high, color):
        return Box((x - hl, y0 - hw, low), (x + hl, y0 + hw, high), color)
    return (
        part(y - .12, .095, .16, 0., .77, (52, 59, 82)),
        part(y + .12, .095, .16, 0., .77, (52, 59, 82)),
        part(y, PEDESTRIAN_HALF_WIDTH_M, PEDESTRIAN_HALF_LENGTH_M, .72, 1.34, (185, 90, 43)),
        part(y, .145, .135, 1.32, 1.62, (180, 138, 106)),
    )
