import numpy as np
import pytest
import torch

from trace_runtime import TracedRuntime, attach_trace, legacy_view


class SimpleDecoder:
    score_threshold = None
    sorted = True
    num_output = 2

    def decode_box(self, boxes):
        return boxes[:, :10]


def test_sidecar_aligns_by_anchor_not_legacy_position():
    scores = torch.tensor([[[0.91, 0.20], [0.35, 0.60], [0.1, 0.25]]]).logit()
    qualities = torch.tensor([[[0.19, 0.50], [0.91, 0.70], [0.45, 0.4]]]).logit()
    tensor = torch.arange(33.).reshape(1, 3, 11)
    ids = torch.tensor([[81, 12, 13]])
    name = ("pedestrian", "bicycle")
    score = scores.sigmoid()
    center = qualities.sigmoid()
    observations = [
        {"box": list(map(float, range(11, 21))), "class": "bicycle",
         "score": float(score[0, 1, 1] * center[0, 1, 0]),
         "cls_score": float(score[0, 0, 0]), "track_id": 12},
        {"box": list(map(float, range(0, 10))), "class": "pedestrian",
         "score": float(score[0, 0, 0] * center[0, 0, 0]),
         "cls_score": float(score[0, 1, 1]), "track_id": 81},
    ]
    frame = {"classification": [scores], "quality": [qualities],
             "instance_id": ids, "prediction": [tensor]}
    res = attach_trace(frame, SimpleDecoder(), name, observations)
    assert legacy_view(res) == observations
    assert [x["anchor_index"] for x in res] == [1, 0]
    assert [x["class_prob"] for x in res] == pytest.approx([.60, .91])
    assert [x["quality_prob"] for x in res] == pytest.approx([.91, .19])
    assert [x["class_margin"] for x in res] == pytest.approx([.25, .71])
    with pytest.raises(ValueError, match="exact raw output"):
        attach_trace(frame, SimpleDecoder(), name, [observations[1], observations[0]])


def test_exact_runtime_keeps_native_temporal_history():
    net = TracedRuntime()
    rng = np.random.default_rng(2026)
    bands = rng.normal(0., .15, (1, 6, 3, 256, 704)).astype(np.float32)
    projection = np.broadcast_to(
        np.array([[250, 352, 0, 0], [0, 128, -250, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
                 dtype=np.float32), (1, 6, 4, 4)).copy()
    batch = {"img": bands, "projection_mat": projection,
             "image_wh": np.broadcast_to(np.array([704, 256], np.float32), (1, 6, 2)).copy(),
             "timestamp": np.array([1.5e9], np.float64),
             "img_metas": [{"T_global": np.eye(4), "T_global_inv": np.eye(4)}]}
    net.reset()
    unmodified = net.base.predict(batch)
    net.reset()
    trace = net.predict(batch)
    assert legacy_view(trace) == unmodified
    assert len(trace) == len({x["anchor_index"] for x in trace}) == 300
    assert len(net.base.detector.head._forward_hooks) == 0
    assert any(x["class_prob"] != x["cls_score"] for x in trace)
    batch["timestamp"] = batch["timestamp"] + .5
    nxt = net.predict(batch)
    assert {r["track_id"] for r in trace} & {r["track_id"] for r in nxt}
