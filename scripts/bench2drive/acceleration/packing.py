"""FP32 packing compatible with the original 6-view evaluation layout."""

from functools import lru_cache

import torch


@lru_cache(maxsize=4)
def _layout(cameras, levels):
    shapes = torch.tensor([levels] * cameras, device="cpu", dtype=torch.int32)
    sizes = shapes.prod(-1).flatten()
    starts = (sizes.cumsum(0) - sizes).view(cameras, -1).int()
    return shapes, starts


def pack_pyramid(levels, inverse=False):
    if inverse or not levels or not all(isinstance(t, torch.Tensor) and t.ndim == 5 for t in levels):
        raise ValueError("only the flat six-view pyramid is supported")
    batch, cameras, channels = levels[0].shape[:3]
    if (batch, cameras) != (1, 6) or any(t.shape[:3] != (batch, cameras, channels) for t in levels):
        raise ValueError("pyramid dimensions disagree")
    shapes, offsets = _layout(cameras, tuple(tuple(t.shape[-2:]) for t in levels))
    packed = torch.cat([t.flatten(3).transpose(2, 3) for t in levels], dim=2)
    return [packed.flatten(1, 2).contiguous(), shapes, offsets]


def use_packing(net, channels_last=False):
    from projects.mmdet3d_plugin.models import sparse4d

    sparse4d.feature_maps_format = pack_pyramid
    if channels_last:
        for module in (net.img_backbone, net.img_neck):
            module.to(memory_format=torch.channels_last)

        def set_layout(module, inputs):
            return (inputs[0].contiguous(memory_format=torch.channels_last), *inputs[1:])

        net.img_backbone.register_forward_pre_hook(set_layout)
