"""Record the confidence belonging to the actual retained raw anchor.

Run the original detector/decoder intact; only verify its sort and attach
traces. The legacy positional cls_score is never overwritten.
"""
from hashlib import file_digest
from pathlib import Path
import sys

import torch


BASE = Path(__file__).resolve().parent
REFERENCE = {
    "native.py": "c6a7927e949acaf3ba60c1a013b4b2edd97101a21884b95694266e6ef2634560",
    "compat.py": "b2b94cba7a3d27c75799489fa2b2fc28763eef53b1cfd14ee984b6421984f4a7",
}
TRACE_FIELDS = ("anchor_index", "class_prob", "quality_prob", "class_margin")
RAW_FIELDS = ("box", "class", "score", "cls_score", "track_id")


def digest(path: Path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def base_runtime():
    for filename, pin in REFERENCE.items():
        if digest(BASE / filename) != pin:
            raise ValueError(f"old verified runtime changed: {filename}")
    sys.path.insert(0, str(BASE))
    try:
        import native
        import compat
        if Path(native.__file__).resolve() != BASE / "native.py" or Path(compat.__file__).resolve() != BASE / "compat.py":
            raise ValueError("wrong frozen runtime on the import path")
    finally:
        sys.path.pop(0)
    return native.Runtime


def legacy_view(traced):
    return [{name: row[name] for name in RAW_FIELDS} for row in traced]


@torch.inference_mode()
def attach_trace(output, decoder, classes, observations):
    if decoder.score_threshold is not None or decoder.sorted is not True:
        raise ValueError("trace requires the exact v3 evaluation decoder config")
    logits = output["classification"][-1]
    quality = output["quality"][-1]
    boxes = output["prediction"][-1]
    track_ids = output["instance_id"]
    if (logits.ndim != 3 or tuple(logits.shape)[0::2] != (1, len(classes)) or len(classes) < 2
            or quality.shape != (*logits.shape[:2], 2)
            or boxes.shape != (*logits.shape[:2], 11)
            or track_ids.shape != logits.shape[:2]
            or len(observations) != decoder.num_output
            or not all(x.isfinite().all() for x in (logits, quality, boxes))):
        raise ValueError("unexpected upstream head trace layout")

    probs = logits.sigmoid()
    peak, label = probs.max(dim=-1)
    score_in_cls_order, cls_order = peak.topk(decoder.num_output, dim=1, sorted=True)
    centre_in_cls_order = quality[..., 0].gather(1, cls_order).sigmoid()
    scores, order = torch.sort(score_in_cls_order * centre_in_cls_order, dim=1, descending=True)
    source = cls_order.gather(1, order)[0]
    aligned_class = score_in_cls_order.gather(1, order)[0]
    aligned_centre = centre_in_cls_order.gather(1, order)[0]
    label = label[0, source]
    ids = track_ids[0, source]
    decoded_boxes = decoder.decode_box(boxes[0, source])
    top2 = probs[0, source].topk(2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    if not torch.equal(aligned_class, top2[:, 0]):
        raise ValueError("trace class index does not identify the intended top class")

    enriched = []
    for i, row in enumerate(observations):
        if set(row) != set(RAW_FIELDS):
            raise ValueError("unexpected raw deployment observation schema")
        expected = {
            "box": decoded_boxes[i].tolist(), "class": classes[int(label[i])],
            "score": float(scores[0, i]), "cls_score": float(score_in_cls_order[0, i]),
            "track_id": int(ids[i]),
        }
        if row != expected:
            raise ValueError(f"decoder trace no longer identifies exact raw output at row {i}")
        enriched.append({**row, "anchor_index": int(source[i]), "class_prob": float(aligned_class[i]),
                         "quality_prob": float(aligned_centre[i]), "class_margin": float(margin[i])})
    return enriched


class TracedRuntime:
    def __init__(self, threads=4):
        self.base = base_runtime()(threads=threads)
        self.pins = {
            **self.base.pins,
            "schema": "mv-sparse4dv3-aligned-trace-runtime-v1",
            "base_schema": self.base.pins["schema"],
            "trace_py_sha256": digest(Path(__file__)),
            "decoder_output_unchanged": True,
            "trace_fields": list(TRACE_FIELDS),
        }

    def reset(self):
        self.base.reset()

    def predict(self, batch):
        outputs = []

        def record(_module, _args, data):
            outputs.append(data)

        with self.base.detector.head.register_forward_hook(record):
            observations = self.base.predict(batch)
        if len(outputs) != 1:
            raise ValueError("expected exactly one genuine head call per observation")
        return attach_trace(outputs[0], self.base.detector.head.decoder, self.base.classes, observations)
