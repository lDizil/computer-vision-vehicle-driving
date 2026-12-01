"""Pinned Sparse4D v3 R50 eval through stock source and a CPU aggregation implementation."""
import ast
from copy import deepcopy
import json
import platform
import runpy
from hashlib import file_digest, sha256
from pathlib import Path
import time

import numpy as np
import torch

import compat


ROOT = Path(__file__).resolve().parent
COMMIT = "4ec96edf0e7d9e80fbd75ef22e1d51a937d3a750"
ASSET = "5beed4d4933ca6448d72586b0f8812863574289ff3c4192de71dc9f46a42f0ed"
ASSET_SIZE = 577164226
SOURCE = "61e58302c2dbbfe5b3ca1820bed966d81598ae25017c93efce7a8acee3753bd4"
CONFIG = "projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704.py"
DEPS = {
    "conv_module.py": "c06d66ecc6e51fb16df318e4e908a28764f8259a024afb6dcffb3896345c1051",
    "fpn.py": "bb28cd8bc3b32b5b184341b316cd199414cc85de46818e75634f6990d0935717",
    "resnet.py": "dce1c414062e6f1878378aa964cd8893d8c0da92b5390ca87d7a54735e38c34d",
    "res_layer.py": "2451e28089c456e53a0cf9fe4376e16cb384692654c9fd86b00e16cdcbd9f113",
    "transformer.py": "cec9f53d82b7c0ff1d3b744305a09f58a882c845dc7f54b18df5037b3068e858",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _config_value(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        if len(node.args) > 1 or any(kw.arg is None for kw in node.keywords):
            raise ValueError("unsupported archived config call")
        positional = {} if not node.args else _config_value(node.args[0])
        if not isinstance(positional, dict):
            raise ValueError("unsupported archived config mapping")
        return positional | {kw.arg: _config_value(kw.value) for kw in node.keywords}
    if isinstance(node, ast.List):
        return [_config_value(el) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_config_value(el) for el in node.elts)
    if isinstance(node, ast.Dict):
        return {_config_value(k): _config_value(v) for k, v in zip(node.keys, node.values, strict=True)}
    return ast.literal_eval(node)


def _archived_literals(config_text):
    tree = ast.parse(config_text)
    keys = {"model", "tracking_threshold", "tracking_test", "class_names", "data_aug_conf"}
    return {
        n.targets[0].id: _config_value(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name) and n.targets[0].id in keys
    }


class Runtime:
    def __init__(self, threads=4):
        if not 1 <= threads <= 4:
            raise ValueError("CPU thread budget must be one to four")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        manifest = ROOT / "source.json"
        if digest(manifest) != SOURCE:
            raise ValueError("publisher source manifest hash mismatch")
        sources = json.loads(manifest.read_bytes())
        if sources["commit"] != COMMIT:
            raise ValueError("unexpected nominal publisher revision")
        hashes = {name: content for name, _, content in sources["blobs"]}
        config_path = ROOT / "official" / CONFIG
        if digest(config_path) != hashes[CONFIG]:
            raise ValueError("publisher config hash mismatch")
        cfg = runpy.run_path(str(config_path))

        artifact = ROOT / "official.pth"
        if artifact.stat().st_size != ASSET_SIZE or digest(artifact) != ASSET:
            raise ValueError("publisher checkpoint hash mismatch")
        data = torch.load(artifact, map_location="cpu", mmap=True, weights_only=True)
        state = data["state_dict"]
        metadata = data["meta"]
        archived_cfg = _archived_literals(metadata["config"])
        if tuple(metadata["CLASSES"]) != tuple(cfg["class_names"]):
            raise ValueError("checkpoint class mapping differs from the official config")

        graph = cfg["model"]
        known_train_graph = deepcopy(graph)
        known_train_graph["head"]["decoder"]["score_threshold"] = -1
        expected_archive = {"model": known_train_graph, "tracking_test": False,
                            "class_names": cfg["class_names"], "data_aug_conf": cfg["data_aug_conf"]}
        if archived_cfg != expected_archive:
            raise ValueError("unexpected released graph/checkpoint configuration difference")
        if (metadata["mmdet_version"], metadata["mmcv_version"]) != ("2.28.2", "1.7.1"):
            raise ValueError("upstream framework version differs from checkpoint metadata")
        self.config_metadata = {
            "mmdet_version": metadata["mmdet_version"],
            "mmcv_version": metadata["mmcv_version"],
            "epoch": metadata["epoch"],
            "iter": metadata["iter"],
            "archived_config_sha256": sha256(metadata["config"].encode()).hexdigest(),
            "archived_vs_release_equal": {k: cfg.get(k) == v for k, v in archived_cfg.items()},
            "known_deltas": {"tracking_test": [False, True], "decoder_score_threshold": [-1, None]},
        }
        self.classes = tuple(cfg["class_names"])
        if cfg["tracking_threshold"] != 0.2 or not cfg["tracking_test"]:
            raise ValueError("unexpected release tracking policy")
        graph["img_backbone"]["pretrained"] = None
        # The fitted priors are persisted as model weights. No fitting to MV.
        graph["head"]["instance_bank"]["anchor"] = state["head.instance_bank.anchor"].numpy()
        graph["head"]["loss_cls"] = None
        graph["head"]["loss_reg"] = None
        modules = compat.install_framework(ROOT, hashes, DEPS)
        self.detector = compat.build_from_cfg(graph, modules.detector)
        expected = self.detector.state_dict()
        if set(expected) != set(state) or len(state) != 819:
            raise ValueError(f"strict state mismatch: missing {set(expected) - set(state)}, "
                             f"extra {set(state) - set(expected)}")
        for key, tensor in state.items():
            if expected[key].shape != tensor.shape or expected[key].dtype != tensor.dtype:
                raise ValueError(f"checkpoint incompatible for {key}")
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"nonfinite checkpoint: {key}")
        self.detector.load_state_dict(state, strict=True)
        self.detector.eval()
        self.detector.requires_grad_(False)
        self.pins = {
            "schema": "mv-sparse4d-v3-cpu-runtime-v1",
            "source_commit": COMMIT,
            "source_manifest_sha256": SOURCE,
            "source_config_sha256": hashes[CONFIG],
            "checkpoint_sha256": ASSET,
            "checkpoint_size": ASSET_SIZE,
            "checkpoint_tensor_count": len(state),
            "checkpoint_parameter_elements": sum(p.numel() for p in self.detector.parameters()),
            "dependencies": DEPS,
            "native_py_sha256": digest(Path(__file__)),
            "compat_py_sha256": digest(Path(compat.__file__)),
            "aggregation": "strict viewport (0,1), grouped bilinear with half pixel; CPU reduction order",
            "framework": {"torch": str(torch.__version__), "numpy": np.__version__,
                          "python": platform.python_version(), "machine": platform.machine(),
                          "omp_cpu_threads": threads},
            "pretrained_backbone_fetch": False,
            "train_only_branches": "no denoising or loss in eval; depth branch state restored as published",
            "publisher_metadata": self.config_metadata,
        }
        self.reset()

    def reset(self):
        self.detector.head.instance_bank.reset()
        self.detector.head.sampler.dn_metas = None
        self._timestamp = None

    @torch.inference_mode()
    def predict(self, batch):
        shapes = {"img": (1, 6, 3, 256, 704), "projection_mat": (1, 6, 4, 4),
                  "image_wh": (1, 6, 2), "timestamp": (1,)}
        tensors = {}
        for name, shape in shapes.items():
            source = batch[name]
            dtype = np.float64 if name == "timestamp" else np.float32
            if (not isinstance(source, np.ndarray) or source.shape != shape
                    or source.dtype != dtype or not np.isfinite(source).all()):
                raise ValueError(f"unexpected input array: {name}")
            tensors[name] = torch.from_numpy(source if source.flags.writeable else source.copy())
        if not torch.equal(tensors["image_wh"], tensors["image_wh"].new_tensor(
                (704, 256)).expand(1, 6, 2)):
            raise ValueError("wrong model viewport")
        metas = batch["img_metas"]
        if not isinstance(metas, list) or len(metas) != 1:
            raise ValueError("expected one frame's reference pose")
        pose, inverse = (np.asarray(metas[0][key]) for key in ("T_global", "T_global_inv"))
        if (pose.shape != (4, 4) or inverse.shape != (4, 4)
                or not np.isfinite(pose).all() or not np.isfinite(inverse).all()
                or not np.allclose(inverse @ pose, np.eye(4), rtol=0, atol=1e-8)):
            raise ValueError("pose and inverse do not compose")
        timestamp = float(batch["timestamp"][0])
        if self._timestamp is not None and not 0.4 <= timestamp - self._timestamp <= 0.6:
            raise ValueError("unexpected temporal interval without clip reset")

        started = time.monotonic()
        result, = self.detector(**tensors, img_metas=metas)
        raw = result["img_bbox"]
        boxes, scores, cls_scores, labels, ids = (
            raw[key].cpu().numpy() for key in
            ("boxes_3d", "scores_3d", "cls_scores", "labels_3d", "instance_ids"))
        if (boxes.shape != (300, 10) or any(len(arr) != 300 for arr in (scores, cls_scores, labels, ids))
                or any(not np.isfinite(arr).all() for arr in (boxes, scores, cls_scores))
                or np.any((labels < 0) | (labels >= len(self.classes)))
                or np.any((scores < 0) | (scores > 1) | (cls_scores < 0) | (cls_scores > 1))
                or len(set(ids.tolist())) != 300 or np.any(ids < 0)):
            raise ValueError("unexpected raw publisher decoder output")
        self._timestamp = timestamp
        self.last_predict_seconds = time.monotonic() - started
        return [
            {"box": box.tolist(), "class": self.classes[int(label)], "score": float(score),
             # As emitted by the release: not reordered like the box vector.
             "cls_score": float(positional_score), "track_id": int(track_id)}
            for box, label, score, positional_score, track_id
            in zip(boxes, labels, scores, cls_scores, ids, strict=True)
        ]
