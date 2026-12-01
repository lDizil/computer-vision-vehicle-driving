"""Small pinhole box renderer for the foreground of the occlusion fixture."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Box:
    lo: tuple
    hi: tuple
    rgb: tuple | None = None  # None selects the parked van material.


_CORNERS = np.asarray(list(product((0, 1), repeat=3)))
_EDGE_START = np.array([i for axis in (1, 2, 4) for i in range(8) if not i & axis])
_EDGE_END = _EDGE_START | np.repeat((1, 2, 4), 4)


class CameraRays:
    def __init__(self, cal, camera_from_world):
        self._cal = cal
        self._rotation = camera_from_world[:3, :3]
        self._translation = camera_from_world[:3, 3]
        self._origin = -self._rotation.T @ self._translation

    def crop(self, box):
        """Conservative pixel-center rectangle after clipping to the near plane."""
        corners = np.where(_CORNERS, box.hi, box.lo)
        xyz = corners @ self._rotation.T + self._translation
        near = self._cal.near_m
        inside = xyz[:, 2] >= near
        if not inside.any():
            return None
        crossing = inside[_EDGE_START] ^ inside[_EDGE_END]
        a, b = xyz[_EDGE_START[crossing]], xyz[_EDGE_END[crossing]]
        intersections = a + (b - a) * ((near - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
        clipped = np.concatenate((xyz[inside], intersections))
        uv = clipped @ self._cal.intrinsic[:2].T / clipped[:, 2:3]
        x0, y0 = np.floor(uv.min(axis=0)).astype(int)
        x1, y1 = np.ceil(uv.max(axis=0)).astype(int) + 1
        x0, x1 = max(0, x0), min(self._cal.width, x1)
        y0, y1 = max(0, y0), min(self._cal.height, y1)
        if x1 <= x0 or y1 <= y0:
            return None
        return slice(y0, y1), slice(x0, x1)

    def rays(self, crop):
        y, x = crop
        intrinsic = self._cal.intrinsic
        u = (np.arange(x.start, x.stop, dtype=np.float64) - intrinsic[0, 2]) / intrinsic[0, 0]
        v = (np.arange(y.start, y.stop, dtype=np.float64) - intrinsic[1, 2]) / intrinsic[1, 1]
        return tuple(a * u[None, :] + b * v[:, None] + c for a, b, c in self._rotation.T)

    def intersection(self, box, rays, *, need_faces=False):
        """Ray/AABB slab test; distances are in pinhole Z (misses are +inf)."""
        shape = rays[0].shape
        near = np.full(shape, -np.inf)
        far = np.full(shape, np.inf)
        hits = np.ones(shape, dtype=bool)
        if need_faces:
            entry_axis, exit_axis = np.zeros(shape, np.int8), np.zeros(shape, np.int8)
        for i, (origin, direction, lo, hi) in enumerate(zip(self._origin, rays, box.lo, box.hi, strict=True)):
            parallel = np.abs(direction) < 1e-12
            hits &= ~parallel | (lo <= origin <= hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (lo - origin) / direction, (hi - origin) / direction
            n = np.where(parallel, -np.inf, np.minimum(a, b))
            f = np.where(parallel, np.inf, np.maximum(a, b))
            if need_faces:
                entry_axis[n > near] = i
                exit_axis[f < far] = i
            np.maximum(near, n, out=near)
            np.minimum(far, f, out=far)
        entry = near >= self._cal.near_m
        depth = np.where(hits & (far >= np.maximum(near, self._cal.near_m)), np.where(entry, near, far), np.inf)
        if need_faces:
            return depth, entry, np.where(entry, entry_axis, exit_axis)
        return depth

    def draw_van(self, bgra, box):
        crop = self.crop(box)
        if crop is None:
            return
        rays = self.rays(crop)
        depth, entry, normal = self.intersection(box, rays, need_faces=True)
        visible = np.isfinite(depth)
        image = bgra[crop]
        for axis in range(3):
            u, v = _face_axes(axis)
            for high in (False, True):
                selected = visible & (normal == axis) & (((rays[axis] < 0) == entry) == high)
                if not selected.any():
                    continue
                distance = depth[selected]
                cols, rows = (round(80 * (box.hi[i] - box.lo[i])) for i in (u, v))
                texture = _van_texture(axis, high, rows, cols)
                sx = _texel(self._origin[u] + rays[u][selected] * distance, box.lo[u], box.hi[u], texture.shape[1])
                sy = _texel(self._origin[v] + rays[v][selected] * distance, box.lo[v], box.hi[v], texture.shape[0])
                image[selected, :3] = texture[sy, sx, ::-1]

    def person_layer(self, van, person, *, bgra=None):
        """Find/draw visible pedestrian pixels, depth-tested against the same opaque van."""
        # The enclosing rectangle avoids recomputing van/ray intersections for each part.
        actor_box = Box(tuple(min(b.lo[i] for b in person) for i in range(3)),
                        tuple(max(b.hi[i] for b in person) for i in range(3)))
        crop = self.crop(actor_box)
        if crop is None:
            return False
        rays = self.rays(crop)
        closest = self.intersection(van, rays)
        visible = False
        for box in person:
            depth = self.intersection(box, rays)
            draw = depth < closest
            if not draw.any():
                continue
            if bgra is None:
                return True
            closest[draw] = depth[draw]
            bgra[crop][draw, :3] = box.rgb[::-1]
            visible = True
        return visible


def _face_axes(normal):
    return tuple(i for i in range(3) if i != normal)


def _texel(distance, lo, hi, size):
    return np.clip(((distance - lo) * size / (hi - lo)).astype(int), 0, size - 1)


@lru_cache(maxsize=6)
def _van_texture(normal, high, rows, cols):
    """Repeat-free material in local face coordinates; no branch-specific patterns."""
    import cv2

    rng = np.random.default_rng(20261201 + 2 * normal + high)
    tex = np.empty((rows, cols, 3), dtype=np.float32)
    tex[:] = (82, 117, 139) if high else (78, 105, 121)
    if normal != 2:
        # Windows, seam, and lower trim have the same coordinates on every run.
        tex[round(rows * .62):round(rows * .86), round(cols * .10):round(cols * .90)] = (54, 72, 81)
        tex[round(rows * .28):round(rows * .30)] = (159, 173, 180)
        tex[:round(rows * .15)] = (46, 49, 51)
        if normal == 0:
            tex[round(rows * .62):round(rows * .86), round(cols * .46):round(cols * .52)] = (78, 105, 121)
    for spacing, amplitude in ((8, 18), (16, 20), (35, 18)):
        patch = rng.normal(0., amplitude, size=(max(2, rows // spacing), max(2, cols // spacing))).astype(np.float32)
        tex += cv2.resize(patch, (cols, rows), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.round(tex).clip(0, 255).astype(np.uint8)
