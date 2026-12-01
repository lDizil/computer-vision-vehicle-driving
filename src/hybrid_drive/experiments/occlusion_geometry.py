"""Positive binocular witnesses for a bounded, lab-only roadside shadow."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, _EGO_WIDTH_M, ForecastObject
from hybrid_drive.geometry.rigid import invert_pose


# Prior for the level, straight, calibrated simulator envelope, not a road policy.
_SURFACE_HYPOTHESES_M = (-1., 0., 1.)
_COMPETING_PLANES_M = (-4., -2.5, 2.5, 4.)
_MIN_NCC = .88
_MIN_UNIQUENESS = .065
_MAX_STATIONARY_SPEED = .8
_MARGIN_M = .35


@dataclass(frozen=True)
class SurfaceWitness:
    capture_sha256: str
    frame_time_us: int
    face: str
    depth_offset_m: float
    correlation: float
    competitor: float


@dataclass(frozen=True)
class ShadowWitness:
    surfaces: tuple[SurfaceWitness, ...]
    entry_x_m: float
    hidden_columns: int
    guard_line_x_m: float


@dataclass(frozen=True)
class ShadowObservation:
    disposition: str
    evidence: ShadowWitness | None = None


def inspect_shadow(snapshot, occluder: ForecastObject) -> ShadowObservation:
    """Check a visible screen and hidden side access geometrically; do not infer occupancy."""
    centre = np.asarray(occluder.center_xyz)
    w, length, h = occluder.size_wlh
    lateral = abs(centre[1])
    if not (1.3 <= w <= 4. and 2. <= length <= 12. and 1.65 <= h <= 4.
            and abs(centre[2] - h / 2) <= .55 and lateral - w / 2 > _EGO_WIDTH_M / 2 + .20
            and lateral <= 6. and np.linalg.norm(occluder.velocity_xy) <= _MAX_STATIONARY_SPEED
            and np.linalg.norm(snapshot.ego_to_world[2, :2]) <= .06 and abs(sin(occluder.yaw)) <= .14):
        return ShadowObservation('outside_screen_envelope')
    axis = np.array((cos(occluder.yaw), sin(occluder.yaw), 0.))
    if axis[0] < 0:
        axis = -axis
    across = np.array((-axis[1], axis[0], 0.))
    rear_face = centre - axis * length / 2
    if not 3. <= rear_face[0] <= 40.:
        return ShadowObservation('outside_screen_envelope')
    pair = {v.calibration.name: v for v in snapshot.views}
    if not {'CAM_L0', 'CAM_R0'} <= pair.keys():
        return ShadowObservation('missing_stereo_pair')
    side = 'CAM_L0' if centre[1] > 0 else 'CAM_R0'
    view_pairs = (('CAM_L0', 'CAM_R0'), ('CAM_F0', side))
    couples = tuple((pair[a], pair[b]) for a, b in view_pairs if a in pair and b in pair
                    and np.linalg.norm(_camera_origin(pair[a]) - _camera_origin(pair[b])) >= .5)
    if not couples:
        return ShadowObservation('missing_stereo_baseline')
    inward = across if centre @ across > 0. else -across
    side_face = centre - inward * w / 2
    if side_face @ inward <= 0.:
        return ShadowObservation('outside_screen_envelope')
    planes = (('rear', rear_face, axis, across, w), ('inboard', side_face, inward, axis, length))
    warnings, screens = [], []
    for name, origin, normal, direction, span in planes:
        if not any(all((origin - _camera_origin(v)) @ normal >= .5 for v in group) for group in couples):
            continue
        measured = []
        for left, right in couples:
            if min((origin - _camera_origin(left)) @ normal, (origin - _camera_origin(right)) @ normal) < .5:
                continue
            offset, score, competitor = _stereo_plane(left, right, origin, normal, direction, span, h)
            if score >= _MIN_NCC and score - competitor >= _MIN_UNIQUENESS:
                measured.append((offset, score, competitor))
        if not measured:
            continue
        lo, hi = min(x[0] for x in measured), max(x[0] for x in measured)
        if hi - lo > 1.:
            continue
        # Stereo ranges within the bracket do not imply an exact plane.
        # Every retained plane in this bracket must block a credited ray.
        screens.append((tuple(origin + d * normal for d in sorted({lo, hi})), normal, direction, span))
        for d in sorted({lo, hi}):
            offset, score, competitor = max((x for x in measured if x[0]==d), key=lambda x: x[1] - x[2])
            warnings.append(SurfaceWitness(snapshot.content_sha256, snapshot.ref_time_us, name, offset, score, competitor))
    rear_offsets = [v.depth_offset_m for v in warnings if v.face == 'rear']
    if not rear_offsets:
        return ShadowObservation('screen_surface_unconfirmed')
    near_edge = rear_face + min(rear_offsets) * axis
    starts = _hidden_columns(snapshot, near_edge, axis, across, w, h, screens)
    if len(starts) < 2:
        return ShadowObservation('side_shadow_not_confirmed')
    entry = min(starts)
    # Reserve one metre for the discrete depth bracket and longitudinal proxy;
    # after actuation it is never evidence that a pedestrian is absent.
    return ShadowObservation('shadow_confirmed', ShadowWitness(
        tuple(warnings), entry, len(starts), min(entry,float(near_edge[0])) - _EGO_FRONT_M - _MARGIN_M - 1.))


def consistent_rear(source, current):
    """Check that the two measurements admit a common stationary range bin."""
    a=[w.depth_offset_m for w in source if w.face=='rear']
    b=[w.depth_offset_m for w in current if w.face=='rear']
    return bool(a and b and min(a)<=max(b) and min(b)<=max(a))


def _stereo_plane(left, right, rear, normal, across, width, height):
    import cv2

    delta = (*_SURFACE_HYPOTHESES_M, *_COMPETING_PLANES_M)
    up = np.array((0., 0., 1.))
    h, v = np.meshgrid(np.linspace(-.27, .27, 3) * width, np.linspace(-.27, .27, 3) * height)
    centres = rear + h.ravel()[:, None] * across + v.ravel()[:, None] * up
    h, v = np.meshgrid(np.linspace(-.14, .14, 7) * width, np.linspace(-.13, .13, 7) * height)
    offsets = h.ravel()[:, None] * across + v.ravel()[:, None] * up
    xyz = centres[None, :, None] + offsets[None, None, :] + np.array(delta)[:, None, None, None] * normal
    one, two = (_sample_gray(cv2, view, xyz) for view in (left, right))
    results = []
    for a, b in zip(one, two, strict=True):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            results.append(None)
            continue
        a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
        textured = (a.std(axis=1) > 3.) & (b.std(axis=1) > 3.)
        if not textured.all():
            results.append(0.)
            continue
        correlations = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        results.append(float(np.min(correlations)))
    measured = [(i, s) for i, s in enumerate(results[:len(_SURFACE_HYPOTHESES_M)]) if s is not None]
    alternatives = results[len(_SURFACE_HYPOTHESES_M):]
    if not measured or any(s is None for s in alternatives):
        return 0., 0., 1.
    i, score = max(measured, key=lambda it: (it[1], -abs(delta[it[0]])))
    return delta[i], score, max(alternatives)


def _sample_gray(cv2, view, xyz):
    shape = xyz.shape[:-1]
    uv, valid = _project(view, xyz.reshape(-1, 3), border=1.)
    gray = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
    u, v = np.where(valid[:, None], uv, 0.).astype(np.float32).reshape(*shape, 2).reshape(-1, shape[-1], 2).transpose(2, 0, 1)
    values = cv2.remap(gray, u.copy(), v.copy(), cv2.INTER_LINEAR).reshape(shape).astype(float)
    values[~valid.reshape(shape)] = np.nan
    return values


def _hidden_columns(snapshot, centre, longitudinal, across, width, height, screens):
    origins = tuple(_camera_origin(view) for view in snapshot.views)
    h_ground = centre[2] - height / 2
    lead = []
    # Only a finite-width, height-bounded slab with visual support can be
    # credited. Cameras without FOV never prove blockage.
    for ahead in (1.2, 2.4, 3.6, 4.8):
        for flank in (-.12, .12):
            p = centre + ahead * longitudinal + flank * width * across
            targets = np.column_stack((np.repeat(p[None, :2], 2, axis=0), h_ground + np.array((.66, 1.35))))
            aimed = np.zeros(2, dtype=bool)
            blocked = True
            for view, origin in zip(snapshot.views, origins, strict=True):
                _, valid = _project(view, targets, border=1.)
                aimed |= valid
                if any(not _blocked(origin, target, screens, height) for target in targets[valid]):
                    blocked = False
                    break
            if blocked and aimed.all():
                lead.append(float(p[0]))
    return tuple(lead)


def _blocked(origin, target, screens, height):
    ray = target - origin
    for faces, normal, direction, span in screens:
        along = ray @ normal
        if along <= 1e-8:
            continue
        hits = tuple(((face - origin) @ normal) / along for face in faces)
        if all(0. < t < 1. and abs((origin+t*ray-face)@direction) <= .36*span
               and abs((origin+t*ray-face)[2]) <= .36*height for face,t in zip(faces,hits,strict=True)):
            return True
    return False


def _camera_origin(view):
    e = view.calibration.ego_to_camera
    return -e[:3, :3].T @ e[:3, 3]


def _project(view, points, *, border):
    c = view.calibration
    xyz = np.asarray(points) @ c.ego_to_camera[:3, :3].T + c.ego_to_camera[:3, 3]
    z = xyz[:, 2]
    q = xyz @ c.intrinsic.T
    valid = z >= c.near_m
    uv = q[:, :2] / np.where(valid, z, 1.)[:, None]
    valid &= ((uv[:, 0] >= border) & (uv[:, 0] <= c.width - 1. - border)
              & (uv[:, 1] >= border) & (uv[:, 1] <= c.height - 1. - border))
    return uv, valid


def rebase_static(occluder: ForecastObject, source, target) -> ForecastObject:
    """Transfer the screened solid by known ego poses, never a hidden actor extrapolation."""
    transform = invert_pose(target.ego_to_world) @ source.ego_to_world
    xyz = transform[:3, :3] @ occluder.center_xyz + transform[:3, 3]
    direction = transform[:3, :3] @ np.array((cos(occluder.yaw), sin(occluder.yaw), 0.))
    return ForecastObject(occluder.object_id, tuple(map(float, xyz)), occluder.size_wlh,
                          float(np.arctan2(direction[1], direction[0])), (0., 0.), occluder.confidence)
