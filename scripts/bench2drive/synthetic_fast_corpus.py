"""Independent, deterministic six-camera RGB pairs for the local Fast pilot.

Add this directory and the repository's src and scripts/bench2drive to PYTHONPATH.
`make_example(split, index)` returns the earlier snapshot, the reference snapshot,
and a label dictionary for raster_targets. The two RGB inputs have no future frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, pi, sin
from numbers import Integral

import numpy as np

from carla_adapter import LOW_SIZE, _build_rig
from reactive_box_raster import Box, CameraRays
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.geometry.rigid import invert_pose


SPLIT_LIMITS = {"train": 128, "dev": 32, "test": 32}
SCENARIO_ORDER = (
    "empty", "static_off_lane", "front_crossing", "longitudinal",
    "full_occlusion", "partial_occlusion", "forward_near", "rear_near",
)
MIN_VISIBLE_PIXELS = 16
DT_S = 0.5
_SEED_FAMILIES = {"train": (0x4F6728B1, 0), "dev": (0x89C1D370, 1), "test": (0xBAD58E42, 2)}
_REAR_AXLE_IN_ACTOR_UE_M = (-1.35, 0.0, -0.2)


@dataclass(frozen=True)
class _Actor:
    instance_id: str
    appearance: str
    xy: tuple[float, float]
    velocity: tuple[float, float]
    yaw: float
    wlh: tuple[float, float, float]
    material: tuple
    phase: float
    future_known: bool

    def position(self, dt_s):
        return self.xy[0] + dt_s * self.velocity[0], self.xy[1] + dt_s * self.velocity[1]


@dataclass(frozen=True)
class _Surface:
    sky: np.ndarray
    asphalt: np.ndarray
    pavers: np.ndarray
    verge: np.ndarray
    gain: np.ndarray
    noise_seed: int
    stripe_phase: float
    verge_edge: float


@dataclass(frozen=True)
class _Scene:
    kind: str
    key: str
    xy: tuple[float, float]
    velocity: tuple[float, float]
    yaw: float
    yaw_rate: float
    surface: _Surface
    props: tuple
    actors: tuple[_Actor, ...]


def make_example(split: str, index: int) -> tuple[CameraSnapshot, CameraSnapshot, dict]:
    """Use a case-insensitive TRAIN/DEV/TEST name and a zero-based split index.

    Box geometry and any next center are expressed in the *current* ego axes.
    scenario_kind is evaluation metadata, not an encoder input.
    """
    scene = _make_scene(split, index)
    previous, _ = _snapshot(scene, -DT_S)
    current, visible = _snapshot(scene, 0.0)
    return previous, current, _labels(scene, current, visible)


def _make_scene(split, index):
    split = split.lower() if isinstance(split, str) else None
    if split not in _SEED_FAMILIES:
        raise ValueError("split must be train, dev, or test")
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < SPLIT_LIMITS[split]:
        raise ValueError(f"index must be in [0, {SPLIT_LIMITS[split]}) for {split}")
    index = int(index)
    family, held_band = _SEED_FAMILIES[split]
    streams = np.random.SeedSequence((family, index, 1)).spawn(4)
    geometry, backdrop, style, identity = (np.random.default_rng(s) for s in streams)

    def held(low, high):
        # Every split uses all eight strata but with disjoint continuous sub-bands.
        rank = geometry.integers(8) + (held_band + geometry.uniform(.15, .85)) / 3
        return float(low + (high - low) * rank / 8)

    def side():
        return 1.0 if geometry.integers(2) else -1.0

    def token():
        return f"{int(identity.integers(0, 1 << 63, dtype=np.uint64)):016x}"

    anchor = (float(backdrop.uniform(-48, 48)), float(backdrop.uniform(-.26, .26)))
    speed = float(geometry.uniform(.3, 4.1)) if geometry.uniform() < .90 else 0.0
    velocity = (speed, float(geometry.uniform(-.16, .16)) if speed else 0.0)
    heading = float(geometry.uniform(-.065, .065))
    yaw_rate = float(geometry.uniform(-.054, .054)) if speed else 0.0
    actors = []

    def add(appearance, x, y, vel=(0.0, 0.0), yaw=None):
        if appearance == "person":
            size = (style.uniform(.40, .62), style.uniform(.40, .66), style.uniform(1.48, 1.91))
            material = _person_material(style)
        elif appearance == "utility":
            size = (style.uniform(2.40, 2.64), style.uniform(4.40, 4.98), style.uniform(2.34, 2.62))
            material = _auto_material(style)
        else:
            size = (style.uniform(1.66, 2.06), style.uniform(3.45, 4.58), style.uniform(1.30, 1.72))
            material = _auto_material(style)
        if yaw is None:
            yaw = atan2(vel[1], vel[0]) if vel != (0.0, 0.0) else float(geometry.uniform(-pi, pi))
        actors.append(_Actor(
            f"actor-{token()}", appearance, (anchor[0] + x, y), vel, yaw, tuple(map(float, size)),
            material, float(style.uniform(0., 2 * pi)), bool(geometry.uniform() >= .09),
        ))

    kind = SCENARIO_ORDER[index % len(SCENARIO_ORDER)]
    cycle = index // len(SCENARIO_ORDER)
    lane_side = side()
    if kind == "empty":
        if cycle % 2:
            kind = "below_resolution"
            add("person", -held(180., 240.), held(8., 21.) * lane_side)
    elif kind == "static_off_lane":
        add("person", held(5.5, 20.5), held(2.3, 5.85) * lane_side)
        if cycle % 2:
            add("car" if cycle % 4 != 3 else "utility", held(7.5, 18.5), -lane_side * held(3.5, 5.0), yaw=0.0)
    elif kind == "front_crossing":
        add("person", held(6.7, 23.2), held(.23, 3.8) * lane_side,
            (float(geometry.uniform(-.48, .48)), -lane_side * float(geometry.uniform(.75, 2.35))))
    elif kind == "longitudinal":
        along = side()
        add("person", held(8.5, 22.8), held(1.15, 4.6) * lane_side,
            (along * float(geometry.uniform(.64, 2.02)), float(geometry.uniform(-.18, .18))))
        if cycle % 2 == 0:
            add("car", held(10.5, 22.1), -lane_side * held(2.5, 3.75),
                (along * float(geometry.uniform(1.7, 4.1)), 0.0))
    elif kind in ("full_occlusion", "partial_occlusion"):
        x, y = held(7.6, 12.5), lane_side * held(.18, .86)
        add("utility", x, y, yaw=float(geometry.uniform(-.065, .065)))
        if kind == "full_occlusion":
            add("person", x + held(3.1, 5.5), y + held(-.09, .09))
        else:
            person_x = x + held(3.35, 4.55)
            edge_y = _side_edge(actors[-1], _pose(*anchor, heading), anchor[0] + person_x, lane_side)
            add("person", person_x, edge_y + lane_side * held(.14, .42),
                (.07, lane_side * float(geometry.uniform(.88, 1.75))))
    elif kind == "forward_near":
        x, y = held(5.3, 9.9), held(.1, 2.06) * lane_side
        add("person", x, y, (float(geometry.uniform(-.31, .75)), -lane_side * float(geometry.uniform(.35, 1.12))))
        if cycle % 3 == 2:
            add("car", x + held(4.1, 6.4), -lane_side * held(3.1, 4.6), yaw=0.0)
    else:
        x, y = -held(5.8, 13.4), held(.09, 2.12) * lane_side
        if cycle % 3 == 1:
            add("car", x, y, (float(geometry.uniform(.6, 2.3)), 0.0), yaw=0.0)
        else:
            add("person", x, y, (float(geometry.uniform(-.72, .87)), -lane_side * float(geometry.uniform(.27, 1.54))))

    surface, props = _backdrop(backdrop, anchor[0])
    return _Scene(kind, token(), anchor, velocity, heading, yaw_rate, surface, props, tuple(actors))


def _side_edge(blocker, ego_pose, target_x, side):
    # Aim near the delivery vehicle's silhouette in the facing stereo side camera.
    camera = _rig()[1][1 if side > 0 else 2]
    world_from_camera = ego_pose @ invert_pose(camera.ego_to_camera)
    camera_x, camera_y = world_from_camera[:2, 3]
    width, length, _ = blocker.wlh
    world_from_blocker = _pose(*blocker.xy, blocker.yaw)
    corners = [world_from_blocker[:2] @ (i * .5 * length, j * .5 * width, 0., 1.)
               for i in (-1, 1) for j in (-1, 1)]
    slope = max(side * (y - camera_y) / (x - camera_x) for x, y in corners)
    return float(camera_y + side * slope * (target_x - camera_x))


def _person_material(rng):
    coats = ((62, 83, 106), (116, 73, 62), (68, 87, 67), (162, 162, 147),
             (85, 67, 82), (50, 55, 60), (136, 122, 88), (98, 116, 127))
    trousers = ((51, 60, 75), (78, 71, 62), (44, 44, 49), (76, 80, 68), (119, 112, 99))
    skin = ((161, 121, 97), (210, 162, 130), (108, 78, 64), (188, 143, 111), (128, 93, 73))
    return tuple(_variation(rng, palette[rng.integers(len(palette))], 10) for palette in (coats, trousers, skin))


def _auto_material(rng):
    colors = ((139, 151, 164), (146, 117, 106), (176, 175, 161), (76, 98, 113),
              (96, 100, 88), (57, 57, 65), (102, 91, 108), (132, 133, 134))
    return (_variation(rng, colors[rng.integers(len(colors))], 13),)


def _variation(rng, rgb, sigma):
    return tuple(float(x) for x in np.clip(np.asarray(rgb) + rng.normal(0, sigma, size=3), 15, 238))


def _backdrop(rng, longitudinal_origin):
    surface = _Surface(
        np.asarray(_variation(rng, (140, 171, 196), 10), dtype=np.float32),
        np.asarray(_variation(rng, (72, 72, 70), 8), dtype=np.float32),
        np.asarray(_variation(rng, (143, 140, 132), 11), dtype=np.float32),
        np.asarray(_variation(rng, (83, 100, 65), 11), dtype=np.float32),
        rng.uniform(.87, 1.09, size=3).astype(np.float32),
        int(rng.integers(1 << 24)), float(rng.uniform(0., 9.)), float(rng.uniform(4.8, 5.75)),
    )
    props = []
    for side in (-1, 1):
        for base_x in (-18.0, 8.0, 29.0):
            if rng.uniform() < .23:
                continue
            x = longitudinal_origin + base_x + rng.uniform(-5., 5.)
            y = side * rng.uniform(8.0, 12.0)
            if rng.integers(2):
                sx, sy, h = rng.uniform(3.8, 7.), rng.uniform(2.7, 4.2), rng.uniform(2.6, 4.1)
                color = _variation(rng, (140, 134, 117), 23)
                parts = (
                    _box((0., 0., .5 * h), (sx, sy, h), color),
                    _box((0., 0., h), (1.04 * sx, 1.04 * sy, .14), (86, 82, 77)),
                    _box((-.26 * sx, -side * .503 * sy, .68 * h), (.24 * sx, .10, .22 * h), (83, 97, 105)),
                    _box((.26 * sx, -side * .503 * sy, .68 * h), (.24 * sx, .10, .22 * h), (83, 97, 105)),
                )
            else:
                trunk, crown = rng.uniform(2., 3.5), rng.uniform(.9, 1.65)
                green = _variation(rng, (68, 95, 55), 14)
                parts = (
                    _box((0., 0., .5 * trunk), (.23, .23, trunk), (92, 75, 61)),
                    _box((0., 0., trunk), (crown, crown, 1.35 * crown), green),
                    _box((.15, -.15, trunk + .57 * crown), (.72 * crown, .66 * crown, .74 * crown), green),
                )
            props.append((_pose(x, y, 0.), parts, 0))
    return surface, tuple(props)


def _box(center, xyz_size, rgb):
    return Box(tuple(c - .5 * s for c, s in zip(center, xyz_size, strict=True)),
               tuple(c + .5 * s for c, s in zip(center, xyz_size, strict=True)), rgb)


def _person(actor, dt_s):
    w, length, h = actor.wlh
    coat, trousers, skin = actor.material
    speed = np.hypot(*actor.velocity)
    stride = min(speed / 1.45, 1.) * sin(actor.phase + dt_s * (4.8 + 1.3 * speed))
    parts = [
        _box((0., 0., .671 * h), (.69 * length, .61 * w, .29 * h), coat),
        _box((.027 * length, 0., .90 * h), (.46 * length, .39 * w, .20 * h), skin),
        _box((.007 * length, 0., .974 * h), (.45 * length, .40 * w, .052 * h), (53, 47, 42)),
    ]
    for side in (-1., 1.):
        leg = side * stride * .21 * length
        y = side * .14 * w
        parts.extend((
            _box((.46 * leg, y, .271 * h), (.34 * length, .25 * w, .46 * h), trousers),
            _box((leg + .035 * length, y, .045 * h), (.48 * length, .25 * w, .09 * h), (44, 43, 46)),
            _box((-.51 * leg, side * .402 * w, .644 * h), (.28 * length, .196 * w, .269 * h), coat),
            _box((-.83 * leg, side * .404 * w, .485 * h), (.26 * length, .191 * w, .092 * h), skin),
        ))
    return tuple(parts)


def _auto(actor):
    w, length, h = actor.wlh
    paint, = actor.material
    glass = (61, 77, 85)
    parts = [
        _box((0., 0., .343 * h), (length, w, .462 * h), paint),
        _box((0., 0., .224 * h), (.999 * length, 1.0 * w, .163 * h), (60, 59, 62)),
    ]
    if actor.appearance == "utility":
        parts.extend((
            _box((-.142 * length, 0., .672 * h), (.708 * length, w, .656 * h), paint),
            _box((.348 * length, 0., .685 * h), (.266 * length, .937 * w, .28 * h), glass),
            _box((.345 * length, 0., .832 * h), (.279 * length, .956 * w, .063 * h), paint),
        ))
    else:
        parts.extend((
            _box((-.056 * length, 0., .736 * h), (.57 * length, .86 * w, .39 * h), glass),
            _box((-.057 * length, 0., .955 * h), (.44 * length, .83 * w, .09 * h), paint),
            _box((-.076 * length, 0., .741 * h), (.048 * length, .88 * w, .383 * h), paint),
        ))
    for side in (-1., 1.):
        y = side * .397 * w
        for x in (-.318 * length, .318 * length):
            parts.append(_box((x, y, .133 * h), (.172 * length, .202 * w, .266 * h), (43, 44, 45)))
        parts.extend((
            _box((.499 * length, y, .464 * h), (.002 * length, .159 * w, .075 * h), (191, 186, 149)),
            _box((-.499 * length, y, .475 * h), (.002 * length, .151 * w, .078 * h), (129, 58, 48)),
        ))
    return tuple(parts)


def _pose(x, y, yaw):
    c, s = cos(yaw), sin(yaw)
    return np.array(((c, -s, 0., x), (s, c, 0., y), (0., 0., 1., 0.), (0., 0., 0., 1.)))


@lru_cache(maxsize=1)
def _rig():
    rig_id, rig = _build_rig(_REAR_AXLE_IN_ACTOR_UE_M, "near_stereo")
    return rig_id, tuple(cal.resized(*LOW_SIZE) for cal in rig)


def _snapshot(scene, dt_s):
    x, y = (p + dt_s * v for p, v in zip(scene.xy, scene.velocity, strict=True))
    pose = _pose(x, y, scene.yaw + dt_s * scene.yaw_rate)
    ego_from_world = invert_pose(pose)
    vx, vy = ego_from_world[:2, :2] @ scene.velocity
    motion = EgoMotion(float(vx), float(vy), 0.0, 0.0)
    bodies = list(scene.props)
    for slot, actor in enumerate(scene.actors, start=1):
        parts = _person(actor, dt_s) if actor.appearance == "person" else _auto(actor)
        bodies.append((_pose(*actor.position(dt_s), actor.yaw), parts, slot))

    rig_id, calibrations = _rig()
    views, per_view = [], []
    for direction, cal in zip(SURROUND_ORDER, calibrations, strict=True):
        rgb, owners = _render(cal, cal.ego_to_camera @ ego_from_world, scene.surface, bodies)
        views.append(SurroundView(direction, cal, rgb))
        per_view.append(np.bincount(owners.ravel(), minlength=len(scene.actors) + 1)[1:])
    tick = 0 if dt_s < 0 else 1
    snapshot = CameraSnapshot(f"fast-synthetic.{scene.key}.{tick}", 1_000_000 + int(dt_s * 1e6),
                              pose, motion, views, rig_id=rig_id)
    return snapshot, np.stack(per_view)


def _render(cal, camera_from_world, surface, bodies):
    image, depth = _ground(cal, camera_from_world, surface)
    owners = np.zeros(depth.shape, dtype=np.int16)
    for pose, parts, slot in bodies:
        rays = CameraRays(cal, camera_from_world @ pose)
        for part in parts:
            crop = rays.crop(part)
            if crop is None:
                continue
            rays_in_crop = rays.rays(crop)
            z, entering, faces = rays.intersection(part, rays_in_crop, need_faces=True)
            closest = depth[crop]
            hit = z < closest
            if not hit.any():
                continue
            closest[hit] = z[hit]
            owners[crop][hit] = slot
            facing_axis = faces[hit]
            from_high = ((rays_in_crop[0][hit] < 0) == entering[hit]) & (facing_axis == 0)
            shade = np.take((.87, .78, 1.0), facing_axis) + .065 * from_high
            image[crop][hit] = np.asarray(part.rgb) * shade[:, None]
    return np.round(image * surface.gain).clip(0, 255).astype(np.uint8), owners


def _ground(cal, camera_from_world, surface):
    origin = -camera_from_world[:3, :3].T @ camera_from_world[:3, 3]
    rays = CameraRays(cal, camera_from_world)
    dx, dy, dz = (v.astype(np.float32) for v in rays.rays((slice(0, cal.height), slice(0, cal.width))))
    down = dz < -1e-6
    depth = np.full(dz.shape, np.inf, dtype=np.float32)
    depth[down] = -origin[2] / dz[down]
    horizon_rgb = .63 * surface.sky + .37 * np.array((202., 205., 200.), dtype=np.float32)
    elevation = dz / np.sqrt(dx * dx + dy * dy + dz * dz)
    sky_t = np.clip(elevation * 3.3, 0., 1.)
    image = horizon_rgb + (surface.sky - horizon_rgb) * sky_t[..., None]
    visible_depth = np.minimum(depth[down], 145.)
    x, y = origin[0] + dx[down] * visible_depth, origin[1] + dy[down] * visible_depth
    ay = np.abs(y)
    curb = surface.verge_edge
    ground_rgb = np.broadcast_to(surface.asphalt, (len(x), 3)).copy()
    paved = (ay >= curb) & (ay < curb + 1.65)
    ground_rgb[paved] = surface.pavers
    ground_rgb[ay >= curb + 1.65] = surface.verge
    ground_rgb[(ay >= curb - .035) & (ay < curb + .045)] *= .75
    seams = ((np.remainder(x, .92) < .024) | (np.remainder(ay - curb, .55) < .018)) & paved
    ground_rgb[seams] *= .86
    divider = (np.abs(ay - 1.78) < .055) & (np.remainder(x + surface.stripe_phase, 7.5) < 3.2)
    ground_rgb[divider] = (197., 195., 181.)
    ground_rgb[np.abs(ay - (curb - .25)) < .055] = (164., 162., 148.)
    ix = np.floor(6.8 * x).astype(np.int32)
    iy = np.floor(6.8 * y).astype(np.int32)
    code = (ix * 73856093) ^ (iy * 19349663) ^ surface.noise_seed
    grain = ((code >> 7) & 255).astype(np.float32) / 255. - .5
    roughness = (13 * grain + 3.0 * np.sin(.78 * x + 1.4 * y)) * np.clip(1 - visible_depth / 95, 0.08, 1)
    ground_rgb += roughness[:, None]
    haze = np.clip(1 - visible_depth / 145, .0, 1.) ** .72
    image[down] = horizon_rgb + haze[:, None] * (ground_rgb - horizon_rgb)
    return image, depth


def _labels(scene, current, visible):
    ego_from_world = invert_pose(current.ego_to_world)

    def transform(position, height):
        return tuple(float(v) for v in ego_from_world[:3] @ (*position, height * .5, 1.0))

    boxes = []
    for actor, pixels in zip(scene.actors, visible.max(axis=0), strict=True):
        if pixels < MIN_VISIBLE_PIXELS:
            continue
        delta = actor.yaw - scene.yaw
        boxes.append({
            "instance_id": actor.instance_id,
            "center": transform(actor.xy, actor.wlh[2]),
            "size_wlh": actor.wlh,
            "yaw": atan2(sin(delta), cos(delta)),
            "future_center": transform(actor.position(DT_S), actor.wlh[2]) if actor.future_known else None,
        })
    return {"next_dt_s": DT_S, "boxes": boxes, "scenario_kind": scene.kind}
