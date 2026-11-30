"""Parity checks against the pinned CUDA forward math using no MV data."""
import math
import warnings

import numpy as np
import pytest
import torch

from compat import cpu_aggregation
from native import Runtime


def scalar_reference(flat, shapes, starts, locations, weights):
    batch, anchors, points, cameras, _ = locations.shape
    levels, groups = weights.shape[-2:]
    channels = flat.shape[-1]
    out = np.zeros((batch, anchors, channels), dtype=np.float64)
    for b, a, p, camera in np.ndindex(batch, anchors, points, cameras):
        u, v = (float(z) for z in locations[b, a, p, camera])
        if not (0 < u < 1 and 0 < v < 1):
            continue
        for level in range(levels):
            h, w = (int(z) for z in shapes[camera, level])
            x, y = u * w - .5, v * h - .5
            x0, y0 = math.floor(x), math.floor(y)
            for ix, iy in ((x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)):
                if 0 <= ix < w and 0 <= iy < h:
                    coefficient = (1.0 - abs(x - ix)) * (1.0 - abs(y - iy))
                    row = int(starts[camera, level]) + iy * w + ix
                    for channel in range(channels):
                        group = channel // (channels // groups)
                        out[b, a, channel] += (float(flat[b, row, channel]) * coefficient
                                               * weights[b, a, p, camera, level, group])
    return out


def test_cuda_grouped_sampler_math():
    rng = np.random.default_rng(41)
    shapes = np.array([[[2, 3], [1, 2]], [[3, 1], [1, 1]]], dtype=np.int32)
    starts = np.array([[0, 6], [8, 11]], dtype=np.int32)
    flat = rng.normal(size=(2, 12, 6)).astype(np.float32)
    locations = rng.uniform(-0.2, 1.2, (2, 3, 4, 2, 2)).astype(np.float32)
    locations[0, 0] = [[(0, .5), (1, .5)], [(.5, 0), (.5, 1)],
                       [(.0001, .5), (.9999, .5)], [(.5, .001), (.5, .999)]]
    weights = rng.uniform(0.0, 0.4, (2, 3, 4, 2, 2, 3)).astype(np.float32)
    reference = scalar_reference(flat, shapes, starts, locations, weights)
    actual = cpu_aggregation(*(torch.from_numpy(x) for x in (flat, shapes, starts, locations, weights)))
    np.testing.assert_allclose(actual.numpy(), reference, rtol=1e-5, atol=4e-7)
    # Exact viewport boundaries must produce zero, not a half-pixel edge contribution.
    boundary = locations.copy()
    boundary[..., 0] = 0
    got = cpu_aggregation(*(torch.from_numpy(x) for x in (flat, shapes, starts, boundary, weights)))
    assert got.count_nonzero().item() == 0


@pytest.fixture(scope="module")
def runtime():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="mmcv\\..*")
        return Runtime()


def test_weights_temporal_id_and_reset(runtime):
    rng = np.random.default_rng(1)
    bands = rng.normal(0, .2, (1, 6, 3, 256, 704)).astype(np.float32)
    projection = np.broadcast_to(
        np.array([[250, 352, 0, 0], [0, 128, -250, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
                 dtype=np.float32), (1, 6, 4, 4)).copy()
    batch = {"img": bands, "projection_mat": projection,
             "image_wh": np.broadcast_to(np.array([704, 256], np.float32), (1, 6, 2)).copy(),
             "timestamp": np.array([1.5e9], np.float64),
             "img_metas": [{"T_global": np.eye(4), "T_global_inv": np.eye(4)}]}
    assert runtime.pins["checkpoint_tensor_count"] == 819
    a = runtime.predict(batch)
    batch["timestamp"] = batch["timestamp"] + .5
    b = runtime.predict(batch)
    assert len(a) == len(b) == 300
    assert {r["track_id"] for r in a} & {r["track_id"] for r in b}
    with pytest.raises(ValueError, match="temporal interval"):
        runtime.predict(batch)
    runtime.reset()
    restarted = runtime.predict(batch)
    assert restarted == a
