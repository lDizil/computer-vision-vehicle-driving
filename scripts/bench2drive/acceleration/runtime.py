"""Install one accelerated stack in a dedicated, manifest-verified worker."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import torch

from .fused import FusedAggregation
from .packing import use_packing
from .stream import cache_features, parallel_snapshot


def install(backend, device, *, packed_detector):
    if device not in ("cuda", "mps") or hasattr(backend, "_profile_pool"):
        raise ValueError("expected a fresh GPU worker")
    if device == "cuda":
        from hybrid_drive.fast import ground_road_projection, metric_bev

        lift = partial(metric_bev.lift_features, use_cuda=True)
        metric_bev.lift_features = ground_road_projection.lift_features = lift
    if packed_detector:
        from projects.mmdet3d_plugin.ops import deformable_aggregation_ext as ext

        net = backend.observer.legacy_capture._runtime.base.detector
        ext.deformable_aggregation_forward = FusedAggregation(device)
        parallel_preparation(backend, workers=6 if device == "mps" else 4)
        shared_tokens(backend)
        offload_features(net, device)
        gpu_head(net, device)
        use_packing(net, channels_last=True)
        cache_features(backend, reuse_inputs=True)
        skip_unused_weights(net)
    else:
        backend._profile_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="frame-rgb")
    parallel_snapshot(backend)


def offload_features(net, device):
    if net.training or not net.use_deformable_func:
        raise ValueError("expected the frozen six-camera detector")
    net.img_backbone.to(device)
    net.img_neck.to(device)
    original = net.extract_feat

    def accelerated(img, return_depth=False, metas=None):
        if return_depth or metas is not None:
            raise ValueError("unsupported diagnostic call")
        result = original(img.to(device))
        return [result[0].contiguous(), result[1].cpu(), result[2].cpu()]

    net.extract_feat = accelerated


def parallel_preparation(backend, workers):
    import sys

    adapter = sys.modules["metric_observer"]
    import numpy as np

    from hybrid_drive.geometry.rigid import invert_pose

    # Keep one pool, read-only views. The detector still consumes both frames in order.
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="frame-rgb")

    def camera_batch(snapshot, prep):
        views = {v.calibration.name: v for v in snapshot.views}
        if len(snapshot.views) != 6 or set(views) != set(prep.MODEL_CAMERAS):
            raise ValueError("Sparse4D camera roster mismatch")
        ordered = [views[n] for n in prep.MODEL_CAMERAS]
        cameras = []
        for v in ordered:
            c = v.calibration
            if (c.width, c.height) != prep.RECTIFIED_WH:
                raise ValueError("unexpected resolution")
            pose = invert_pose(c.ego_to_camera)
            cameras.append(
                dict(
                    camera=c.name, camera_to_ego_rotation=pose[:3, :3], camera_to_ego_translation=pose[:3, 3]
                )
            )
        _, _, transform = prep._camera_geometry(tuple(cameras))
        images = list(pool.map(prep._processed_rgb, [v.rgb for v in ordered]))
        project = [
            prep._projection(v.calibration.intrinsic, v.calibration.ego_to_camera, transform) for v in ordered
        ]
        world = snapshot.ego_to_world @ transform
        stamp = snapshot.ref_time_us / 1e6
        return dict(
            img=np.ascontiguousarray(np.stack(images)[None], dtype=np.float32),
            projection_mat=np.array(project, dtype=np.float32)[None],
            image_wh=np.tile(np.array(prep.INPUT_WH, dtype=np.float32), (1, 6, 1)),
            timestamp=np.array([stamp], dtype=np.float64),
            img_metas=[dict(T_global=world, T_global_inv=np.linalg.inv(world), timestamp=stamp)],
        ), transform

    adapter._camera_batch = camera_batch
    backend._profile_pool = pool


def gpu_head(net, device):
    head = net.head.to(device)

    def pre(module, args):
        pyramid, meta = args
        moved = {
            **meta,
            "image_wh": meta["image_wh"].to(device),
            "projection_mat": meta["projection_mat"].to(device),
        }
        raw = meta["timestamp"]
        if head.instance_bank.cached_anchor is None:
            module._profile_time_origin = raw.clone()
        # Subtract at FP64 on CPU first, retaining the original interval even for MPS.
        moved["timestamp"] = (raw - module._profile_time_origin).float().to(device)
        return pyramid, moved

    def post(module, args, out):
        # The verified CPU decoder and trace must see exactly the same tensors.
        result = dict(out)
        for k in ("prediction", "classification", "quality"):
            result[k] = [*out[k][:-1], out[k][-1].cpu()]
        result["instance_id"] = out["instance_id"].cpu()
        return result

    head.register_forward_pre_hook(pre)
    head.register_forward_hook(post)


def shared_tokens(backend):
    # Request-local reuse only; no stale scene or ablation can carry across calls.
    import threading

    local = threading.local()
    original = backend.risk.bridge.forward

    def reuse(features, scene, *, camera_directions=None):
        store = getattr(local, "store", None)
        if store is None:
            return original(features, scene, camera_directions=camera_directions)
        key = (id(features), id(scene), features.feature_maps._version, camera_directions)
        if key not in store:
            store[key] = original(features, scene, camera_directions=camera_directions)
        return store[key]

    backend.risk.bridge.forward = reuse
    inspect = backend._observe_prepared

    def observe(*a, **kw):
        if kw.get("prelabel_observer") is not None:
            return inspect(*a, **kw)
        local.store = {}
        try:
            return inspect(*a, **kw)
        finally:
            del local.store

    backend._observe_prepared = observe


def skip_unused_weights(net):
    # The pinned transformer uses only self.attn(...)[0].
    from mmcv.cnn.bricks.transformer import MultiheadAttention

    def output_only(layer, args, kwargs):
        if args or "need_weights" in kwargs or layer.training:
            raise RuntimeError("attention contract changed")
        return args, {**kwargs, "need_weights": False}

    count = 0
    for module in net.head.modules():
        if isinstance(module, MultiheadAttention) and type(module.attn) is torch.nn.MultiheadAttention:
            module.attn.register_forward_pre_hook(output_only, with_kwargs=True)
            count += 1
    if not count:
        raise RuntimeError("no eligible attention modules")
    return count
