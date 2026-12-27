from types import SimpleNamespace

import pytest
import torch
from acceleration.fused import FusedAggregation
from acceleration.packing import pack_pyramid
from acceleration.stream import cache_features


class Frame:
    def __init__(self, n, rig="r"):
        self.rig_id = rig
        self.content_sha256 = f"frame-{n}"
        self.ref_time_us = n


def fixture(**opts):
    net = SimpleNamespace(extract_feat=lambda frame: [torch.tensor([frame.ref_time_us])])
    state = SimpleNamespace(broken=False)

    def observe(a, b):
        values = [net.extract_feat(x)[0].item() for x in (a, b)]
        if state.broken:
            raise ValueError("detector failure")
        return values

    obs = SimpleNamespace(
        observe=observe,
        legacy_capture=SimpleNamespace(_runtime=SimpleNamespace(base=SimpleNamespace(detector=net))),
    )
    model = SimpleNamespace(observer=obs)
    cache_features(model, **opts)
    return model, state


def test_cache_exact_object_and_eviction():
    model, _ = fixture()
    o = model.observer
    frames = [Frame(i) for i in range(25)]
    for i in range(10, 21):
        assert o.observe(frames[i - 10], frames[i]) == [i - 10, i]
    assert model.reuse_counts["hits"] == 1
    assert o.observe(Frame(11), frames[21]) == [11, 21]
    assert model.reuse_counts["hits"] == 1
    assert o.observe(frames[12], Frame(22, "other")) == [12, 22]
    assert model.reuse_counts["hits"] == 1
    model, _ = fixture()
    for i in range(1, 13):
        model.observer.observe(Frame(-1), frames[i])
    assert model.observer.observe(frames[1], frames[13]) == [1, 13]
    assert model.reuse_counts["hits"] == 0


def test_cache_clears_after_rewind_or_failure():
    model, state = fixture()
    one, two, three = Frame(1), Frame(2), Frame(3)
    model.observer.observe(one, two)
    model.observer.observe(one, two)
    state.broken = True
    with pytest.raises(ValueError):
        model.observer.observe(Frame(1), three)
    state.broken = False
    assert model.observer.observe(two, Frame(4)) == [2, 4]
    assert model.reuse_counts["hits"] == 0
    model, _ = fixture()
    model.observer.observe(one, three)
    model.observer.observe(one, two)
    model.observer.observe(three, Frame(4))
    assert model.reuse_counts["hits"] == 0


def test_pyramid_camera_and_level_order():
    levels = [torch.arange(6 * 2 * 3 * 4).reshape(1, 6, 2, 3, 4), torch.full((1, 6, 2, 2, 1), -2)]
    packed, shapes, offsets = pack_pyramid(levels)
    expected = torch.cat([torch.cat([t[0, c].flatten(1).T for t in levels]) for c in range(6)])
    assert torch.equal(packed[0], expected)
    assert offsets.tolist() == [[14 * i, 14 * i + 12] for i in range(6)]
    assert shapes.tolist() == [[[3, 4], [2, 1]]] * 6


def test_global_budget():
    model, _ = fixture(capacity_bytes=8)
    a, b, c, d = [Frame(n) for n in range(4)]
    model.observer.observe(a, b)
    model.observer.observe(a, c)
    assert model.observer.observe(b, d) == [1, 3]
    assert model.reuse_counts["hits"] == 0
    assert model.reuse_counts["peak_payload_bytes"] == 8


def test_invalid_layout_rejected_before_kernel_dispatch():
    # Use CPU so an invalid layout cannot require a hardware test runner.
    op = FusedAggregation("cpu")
    x = torch.zeros(1, 2, 4)
    shape = torch.ones(1, 1, 2, dtype=torch.int32)
    offsets = torch.tensor([[2]], dtype=torch.int32)
    xy = torch.zeros(1, 1, 1, 1, 2)
    weights = torch.ones(1, 1, 1, 1, 1, 1)
    with pytest.raises(ValueError, match="out-of-bounds"):
        op(x, shape, offsets, xy, weights)
    with pytest.raises(ValueError, match="invalid sampling"):
        op(x, shape, offsets, xy.squeeze(), weights)


def test_detector_cache_recomputes_modified_features():
    net = SimpleNamespace(extract_feat=lambda frame: [torch.tensor([frame.ref_time_us])])
    obs = SimpleNamespace(
        legacy_capture=SimpleNamespace(_runtime=SimpleNamespace(base=SimpleNamespace(detector=net)))
    )
    obs.observe = lambda a, b: (net.extract_feat(a)[0], net.extract_feat(b)[0])
    model = SimpleNamespace(observer=obs)
    cache_features(model)
    a, b, c = Frame(1), Frame(2), Frame(3)
    obs.observe(a, b)[1].zero_()
    assert obs.observe(b, c)[0].item() == 2
    assert model.reuse_counts["hits"] == 0
