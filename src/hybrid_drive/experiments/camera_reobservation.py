"""Re-observe a published actor region without extrapolating its old velocity."""

from dataclasses import dataclass, replace
from math import atan2, cos, sin

import numpy as np

from hybrid_drive.contracts._validation import finite_real, identifier
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.neural.scene_bridge import _CORNER_SIGNS, _select_camera, _visible_roi
from hybrid_drive.safety.physical_track_agreement import _iou, _roi_observation, _visible_height


Region = tuple[float, float, float, float]
_MAX_HISTORY = 24
_MAX_AGE_US = 6_000_000
_MAX_STEP_US = 600_000
_MAX_CAPTURE_SKEW_US = 50_000
_MIN_POINTS = 7


@dataclass(frozen=True)
class VisualSeed:
    camera_name: str
    xyxy: Region
    rgb_sha256: str
    tracking_rgb_sha256: str | None = None

    def __post_init__(self):
        identifier(self.camera_name, 'camera name')
        r = tuple(finite_real(x, 'actor region coordinate') for x in self.xyxy)
        if len(r) != 4 or not _inside(r):
            raise ValueError('The source actor must have an entirely visible region')
        hashes = (self.rgb_sha256,) if self.tracking_rgb_sha256 is None else (self.rgb_sha256, self.tracking_rgb_sha256)
        if any(not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
               for value in hashes):
            raise ValueError('The source region must retain its RGB digest')
        object.__setattr__(self, 'xyxy', r)


@dataclass(frozen=True)
class CameraReobservation:
    status: str
    actor_id: str | None = None
    steps: int = 0
    source_points: int = 0
    remaining_points: int = 0
    current_roi_xyxy: Region | None = None
    roi_iou: float | None = None
    previous_roi_iou: float | None = None
    previous_roi_xyxy: Region | None = None


def localized_region(actor, snapshot):
    selected = _select_camera(actor, tuple(view.calibration for view in snapshot.views))
    if selected is None:
        return None
    i, roi = selected
    view = snapshot.views[i]
    if not _inside(roi):
        return None
    digest = _roi_observation(view.rgb, roi, roi)
    return VisualSeed(view.calibration.name, roi, digest) if digest is not None else None


def bind_tracking_seed(seed: VisualSeed, independent: CameraSnapshot, tracking: CameraSnapshot) -> VisualSeed:
    """Different rectifications need not be byte-equal, but must depict the same source patch."""
    seed = replace(seed, tracking_rgb_sha256=None)
    high, low = (_camera(snapshot, seed.camera_name) for snapshot in (independent, tracking))
    if high is None or low is None or _roi_observation(high.rgb, seed.xyxy, seed.xyxy) != seed.rgb_sha256:
        return seed
    digest = _roi_observation(low.rgb, seed.xyxy, seed.xyxy)
    if digest is None:
        return seed
    a, b = (_coarse_signature(view.rgb, seed.xyxy) for view in (high, low))
    if a is not None and b is not None and float(a @ b) >= .75:
        return replace(seed, tracking_rgb_sha256=digest)
    return seed


def reobserve_actor(
    seed: VisualSeed, source_sha256: str, current: CameraSnapshot, source_size_wlh,
    frames: tuple[CameraSnapshot, ...], boxes: tuple[ForecastObject, ...],
) -> CameraReobservation:
    """Track only source pixels; associate a measured current box in two views in time.

    This does not produce depth or a free-space estimate. A missing, ambiguous or
    out-of-envelope visual track never becomes a current candidate veto.
    """
    if not 3 <= len(frames) <= _MAX_HISTORY or frames[-1].content_sha256 != current.content_sha256:
        return CameraReobservation('missing_causal_history')
    source = next((i for i, frame in enumerate(frames) if frame.content_sha256 == source_sha256), None)
    if source is None or len(frames) - source < 3:
        return CameraReobservation('missing_source_or_history')
    piece = frames[source:]
    stamps = tuple(f.ref_time_us for f in piece)
    if (stamps[-1] - stamps[0] > _MAX_AGE_US or any(f.rig_id != current.rig_id for f in piece)
            or any(not 0 < b - a <= _MAX_STEP_US for a, b in zip(stamps, stamps[1:]))):
        return CameraReobservation('missing_or_foreign_exposure')
    views = tuple(_camera(obs, seed.camera_name) for obs in piece)
    if any(v is None for v in views) or any(not _same_lens(views[0], v) for v in views[1:]):
        return CameraReobservation('camera_changed')
    hashes = {v.pixels_sha256 for v in views}
    exposures = tuple(v.capture_us for v in views)
    if (len(hashes) != len(views)
            or (any(t is not None for t in exposures)
                and (any(t is None for t in exposures)
                    or any(abs(t - ref) > _MAX_CAPTURE_SKEW_US for t, ref in zip(exposures, stamps, strict=True))
                    or any(not 0 < b - a <= _MAX_STEP_US for a, b in zip(exposures, exposures[1:]))))):
        return CameraReobservation('repeated_or_incompatible_exposure')
    if (seed.tracking_rgb_sha256 is None
            or _roi_observation(views[0].rgb, seed.xyxy, seed.xyxy) != seed.tracking_rgb_sha256):
        return CameraReobservation('source_pixels_unbound')
    return _track_and_match(seed, source_size_wlh, piece, views, boxes)


def _camera(snapshot, name):
    return next((v for v in snapshot.views if v.calibration.name == name), None)


def _coarse_signature(rgb, roi):
    h, w, _ = rgb.shape
    x0, y0, x1, y1 = _inset_box(np.asarray(roi) * [w, h, w, h] - .5, .15)
    xx = np.linspace(x0, x1, 10).round().astype(int)
    yy = np.linspace(y0, y1, 10).round().astype(int)
    patch = rgb[np.ix_(yy, xx)].mean(axis=2).reshape(-1)
    patch -= patch.mean()
    magnitude = float(np.linalg.norm(patch))
    return patch / magnitude if magnitude >= 50. else None


def _track_and_match(seed, source_size, frames, views, boxes):
    import cv2

    gray = cv2.cvtColor(views[0].rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    # Guard the CPU work. Incoming video is already rectified and reduced.
    if min(w, h) < 32 or w * h > 512_000:
        return CameraReobservation('tracking_resolution_outside_budget')
    normalizer = np.asarray([w, h, w, h])
    box = np.asarray(seed.xyxy) * normalizer - .5
    x0, y0, x1, y1 = _inset_box(box, .15)
    ix, iy, ax, ay = map(int, (np.ceil(x0), np.ceil(y0), np.floor(x1), np.floor(y1)))
    if ax - ix < 6 or ay - iy < 6:
        return CameraReobservation('source_too_small')
    mask = np.zeros_like(gray)
    mask[iy:ay + 1, ix:ax + 1] = 255
    anchor = _unit_patch(gray, box, cv2)
    if anchor is None:
        return CameraReobservation('source_texture_missing')
    pts = cv2.goodFeaturesToTrack(gray, 48, .015, 2., mask=mask, blockSize=3)
    count = 0 if pts is None else len(pts)
    if count < _MIN_POINTS:
        return CameraReobservation('source_features_missing', source_points=count)

    original_box = box
    tracked_regions = [seed.xyxy]
    observed_motion = 0.
    for i, view in enumerate(views[1:], 1):
        next_gray = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
        points = _consistent_points(gray, next_gray, pts, cv2)
        if points is None:
            return CameraReobservation('flow_lost', steps=i-1, source_points=count)
        past, now = points
        update = _move_region(box, past, now)
        if update is None:
            return CameraReobservation('flow_deformed', steps=i-1, source_points=count, remaining_points=len(now))
        next_box, pts = update
        if len(pts) < max(_MIN_POINTS, .60 * count):
            return CameraReobservation('too_few_original_features', steps=i-1, source_points=count, remaining_points=len(pts))
        if not _inside((next_box + .5) / normalizer):
            return CameraReobservation('tracked_actor_left_view', steps=i-1, source_points=count, remaining_points=len(pts))
        patch = _unit_patch(next_gray, next_box, cv2)
        if patch is None or float(anchor @ patch) < .55:
            return CameraReobservation('appearance_mismatch', steps=i-1, source_points=count, remaining_points=len(pts))
        observed_motion = max(observed_motion, float(np.max(np.abs(next_box-original_box))))
        tracked_regions.append(tuple(map(float, (next_box + .5) / normalizer)))
        box, gray = next_box, next_gray

    # A new frame ID or a changed background does not prove that the local
    # patch was updated. Conservatively abstain for stationary image regions.
    if observed_motion < 1.5:
        return CameraReobservation('no_local_image_motion', steps=len(views)-1,
                                   source_points=count, remaining_points=len(pts))
    current_region = tracked_regions[-1]
    options = []
    overlap = []
    stationary_not_ruled_out = False
    for actor in boxes:
        if not _visible_height(actor):
            continue
        present = _project(actor, views[-1].calibration)
        if present is None:
            continue
        iou = _iou(present, current_region)
        if iou < .30:
            continue
        overlap.append(actor.object_id)
        if iou < .55 or any(not .65 <= a / b <= 1.55 for a, b in zip(actor.size_wlh, source_size, strict=True)):
            continue
        # Compare with the stationary object projected through the same ego
        # motion. A static surface can otherwise look like a moving actor.
        comparisons = tuple(_motion_overlap(actor, frames[-1], frames[j], views[j], tracked_regions[j])
                            for j in (-2, -3))
        if not all(moving >= .50 for moving, _ in comparisons):
            continue
        if not all(moving - stationary >= .06 for moving, stationary in comparisons):
            stationary_not_ruled_out = True
            continue
        options.append((actor.object_id, iou, comparisons[0][0]))
    fields = dict(steps=len(views)-1, source_points=count, remaining_points=len(pts), current_roi_xyxy=current_region, previous_roi_xyxy=tracked_regions[-2])
    if len(overlap) > 1:
        return CameraReobservation('competing_current_boxes', **fields)
    if not options:
        reason = 'stationary_projection_not_ruled_out' if stationary_not_ruled_out else 'no_consistent_fresh_box'
        return CameraReobservation(reason, **fields)
    ((actor, iou, past_iou),) = options
    return CameraReobservation('confirmed', actor, **fields, roi_iou=iou, previous_roi_iou=past_iou)


def _inside(r):
    return 0. < r[0] < r[2] < 1. and 0. < r[1] < r[3] < 1.


def _same_lens(a, b):
    return ((a.direction, a.calibration.width, a.calibration.height) ==
            (b.direction, b.calibration.width, b.calibration.height)
            and a.calibration.near_m == b.calibration.near_m
            and np.array_equal(a.calibration.intrinsic, b.calibration.intrinsic)
            and np.array_equal(a.calibration.ego_to_camera, b.calibration.ego_to_camera))


def _inset_box(box, inset):
    x0, y0, x1, y1 = box
    dx, dy = inset * (x1 - x0), inset * (y1 - y0)
    return x0 + dx, y0 + dy, x1 - dx, y1 - dy


def _unit_patch(gray, box, cv2):
    x0, y0, x1, y1 = _inset_box(box, .15)
    x, y = np.meshgrid(np.linspace(x0, x1, 24, dtype=np.float32), np.linspace(y0, y1, 24, dtype=np.float32))
    patch = cv2.remap(gray, x, y, cv2.INTER_LINEAR).reshape(-1).astype(np.float32)
    patch -= patch.mean()
    magnitude = float(np.linalg.norm(patch))
    return patch / magnitude if magnitude >= 24 * 5. else None


def _consistent_points(gray, next_gray, pts, cv2):
    options = dict(winSize=(17, 17), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .01))
    forward, status, _ = cv2.calcOpticalFlowPyrLK(gray, next_gray, pts, None, **options)
    if forward is None:
        return None
    valid = status[:, 0].astype(bool) & np.isfinite(forward).all(axis=(1, 2))
    if not valid.any():
        return None
    start, fwd = pts[valid], forward[valid]
    backward, status, _ = cv2.calcOpticalFlowPyrLK(next_gray, gray, fwd, None, **options)
    if backward is None:
        return None
    error = np.linalg.norm((backward-start)[:, 0], axis=1)
    valid = status[:, 0].astype(bool) & (error <= .85)
    return (start[valid, 0], fwd[valid, 0]) if valid.sum() >= _MIN_POINTS else None


def _move_region(box, past, now):
    row, col = np.triu_indices(len(past), 1)
    distances = np.linalg.norm(past[row] - past[col], axis=1)
    supported = distances >= 4.
    if not supported.any():
        return None
    changed = np.linalg.norm(now[row] - now[col], axis=1)
    scale = float(np.median(changed[supported] / distances[supported]))
    if not .65 <= scale <= 1.55:
        return None
    translation = np.median(now - scale * past, axis=0)
    error = np.linalg.norm(now - (scale * past + translation), axis=1)
    valid = error <= np.clip(.12 * np.linalg.norm(box[2:] - box[:2]), 1., 2.5)
    if not valid.any():
        return None
    translation = np.median(now[valid] - scale * past[valid], axis=0)
    return box * scale + np.tile(translation, 2), np.ascontiguousarray(now[valid, None, :], dtype=np.float32)


def _motion_overlap(actor, current, previous, view, roi):
    scores = []
    for velocity in (actor.velocity_xy, (0., 0.)):
        moved = _actor_at_previous_frame(actor, current, previous, velocity)
        projected = _project(moved, view.calibration) if moved is not None else None
        scores.append(_iou(projected, roi) if projected is not None else 0.)
    return tuple(scores)


def _actor_at_previous_frame(actor, current, previous, velocity):
    dt = (current.ref_time_us - previous.ref_time_us) / 1e6
    current_to_before = invert_pose(previous.ego_to_world) @ current.ego_to_world
    xyz = np.asarray(actor.center_xyz) - dt * np.array([*velocity, 0.])
    center = current_to_before[:3, :3] @ xyz + current_to_before[:3, 3]
    if max(map(abs, center)) > 10_000.:
        return None
    axis = current_to_before[:3, :3] @ [cos(actor.yaw), sin(actor.yaw), 0.]
    return ForecastObject(actor.object_id, tuple(center), actor.size_wlh, atan2(axis[1], axis[0]), (0., 0.), actor.confidence)


def _project(actor, calibration):
    w, length, h = actor.size_wlh
    c, s = cos(actor.yaw), sin(actor.yaw)
    rotation = np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
    corners = (np.asarray(_CORNER_SIGNS) * (length, w, h)) @ rotation.T + actor.center_xyz
    visible = _visible_roi(corners, calibration)
    return visible[0] if visible is not None and _inside(visible[0]) else None
