"""Inference-only framework glue for the verified v3.0 Sparse4D graph."""
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import warnings

import torch
from torch import nn
from torch.nn import functional as F


class Registry(dict):
    def register_module(self, name=None):
        def register(cls):
            key = name or cls.__name__
            if key in self:
                raise ValueError(f"duplicate registry entry: {key}")
            self[key] = cls
            return cls
        return register


def build_from_cfg(cfg, registry, default_args=None):
    kwargs = dict(default_args or {}) | dict(cfg)
    name = kwargs.pop("type")
    return registry[name](**kwargs)


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg
        self.fp16_enabled = False


class Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float32))

    def forward(self, tensor):
        return tensor * self.scale


class InferenceOnlySampler:
    """SparseBox3DTarget contributes no state and no eval denoising."""
    def __init__(self, **_training_options):
        self.dn_metas = None


def plain_decorator(**_kwargs):
    return lambda fn: fn


def activation(cfg):
    return build_from_cfg(cfg, {"ReLU": nn.ReLU})


def conv(cfg, *args, **kwargs):
    cfg = dict(cfg or {"type": "Conv2d"})
    if cfg.pop("type") != "Conv2d":
        raise NotImplementedError("only the pinned standard convolution is supported")
    return nn.Conv2d(*args, **cfg, **kwargs)


def norm(cfg, num_features, postfix=""):
    cfg = dict(cfg)
    layer_name = cfg.pop("type")
    requires_grad = cfg.pop("requires_grad", True)
    typ = {"BN": nn.BatchNorm2d, "LN": nn.LayerNorm}[layer_name]
    layer = typ(num_features, **cfg)
    layer.requires_grad_(requires_grad)
    return layer_name.lower() + str(postfix), layer


def dropout(cfg):
    cfg = dict(cfg)
    if cfg.pop("type") != "Dropout":
        raise NotImplementedError("only the pinned standard dropout is supported")
    return nn.Dropout(p=cfg.pop("drop_prob"), **cfg)


def constant_init(module, val, bias=0):
    nn.init.constant_(module.weight, val)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)


def kaiming_init(module, a=0, mode="fan_out", nonlinearity="relu", bias=0,
                 distribution="normal"):
    init = {"normal": nn.init.kaiming_normal_, "uniform": nn.init.kaiming_uniform_}
    init[distribution](module.weight, a=a, mode=mode, nonlinearity=nonlinearity)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)


def unavailable(*_args, **_kwargs):
    raise NotImplementedError("not used by the frozen inference-only graph")


def cpu_aggregation(flat, shapes, starts, locations, weights):
    """CUDA forward's strict viewport and bilinear group sum, without atomic add."""
    batch, anchors, points, cameras, xy = locations.shape
    channels = flat.shape[-1]
    levels, groups = weights.shape[-2:]
    if xy != 2 or flat.shape[0] != batch or channels % groups:
        raise ValueError("invalid aggregation layout")
    if (weights.shape != (batch, anchors, points, cameras, levels, groups)
            or shapes.shape != (cameras, levels, 2) or starts.shape != (cameras, levels)):
        raise ValueError("invalid aggregation layout")
    width_per_group = channels // groups
    output = flat.new_zeros((batch, anchors, groups, width_per_group))
    shape_table = shapes.tolist()
    start_table = starts.tolist()
    for camera in range(cameras):
        camera_xy = locations[:, :, :, camera]
        valid = ((camera_xy > 0) & (camera_xy < 1)).all(dim=-1, keepdim=True)
        grid = torch.where(valid, camera_xy * 2 - 1, -3)
        for level in range(levels):
            height, width = shape_table[camera][level]
            start = start_table[camera][level]
            frame = flat[:, start:start + height * width]
            frame = frame.transpose(1, 2).unflatten(2, (height, width))
            sampled = F.grid_sample(frame, grid, mode="bilinear", padding_mode="zeros",
                                    align_corners=False)
            sampled = sampled.permute(0, 2, 3, 1).unflatten(3, (groups, width_per_group))
            output.add_((sampled * weights[:, :, :, camera, level, :, None]).sum(dim=2))
    return output.flatten(2)


def _module(name, **attrs):
    if name in sys.modules:
        raise RuntimeError(f"isolated runner has unexpected package collision: {name}")
    module = ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    if "." in name:
        outer, inner = name.rsplit(".", 1)
        setattr(sys.modules[outer], inner, module)
    return module


def _package(name, **attrs):
    return _module(name, __path__=[], **attrs)


def _load(name, path, digest, package=False):
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"source hash mismatch: {path.name}")
    module = sys.modules[name] if package else _module(name)
    module.__file__ = str(path)
    module.__package__ = name if package else name.rsplit(".", 1)[0]
    exec(compile(content, str(path), "exec"), vars(module))
    return module


def install_framework(root: Path, publisher_hashes, dependency_hashes):
    """Register only the stock inference graph in this dedicated process."""
    backbone, neck, head, detector, coder, sampler = (Registry() for _ in range(6))
    keys = ("ATTENTION", "PLUGIN_LAYERS", "POSITIONAL_ENCODING", "FEEDFORWARD_NETWORK",
            "TRANSFORMER_LAYER", "TRANSFORMER_LAYER_SEQUENCE", "NORM_LAYERS", "LOSSES")
    regs = {key: Registry() for key in keys}
    regs["NORM_LAYERS"]["LN"] = nn.LayerNorm
    sampler["SparseBox3DTarget"] = InferenceOnlySampler

    _package("mmcv")
    cnn = _package("mmcv.cnn", Linear=nn.Linear, Scale=Scale, build_activation_layer=activation,
                   build_conv_layer=conv, build_norm_layer=norm, build_plugin_layer=unavailable,
                   constant_init=constant_init, xavier_init=unavailable, bias_init_with_prob=unavailable)
    _package("mmcv.cnn.bricks")
    _module("mmcv.cnn.bricks.registry", **regs)
    _module("mmcv.cnn.bricks.drop", build_dropout=dropout)
    _module("mmcv.cnn.bricks.activation", build_activation_layer=activation)
    _module("mmcv.cnn.bricks.conv", build_conv_layer=conv)
    _module("mmcv.cnn.bricks.norm", build_norm_layer=norm)
    _module("mmcv.cnn.bricks.padding", build_padding_layer=unavailable)
    _module("mmcv.cnn.utils", constant_init=constant_init, kaiming_init=kaiming_init)
    _module("mmcv.utils", build_from_cfg=build_from_cfg, ConfigDict=dict,
            deprecated_api_warning=lambda *_a, **_k: lambda fn: fn,
            to_2tuple=nn.modules.utils._pair, _BatchNorm=nn.modules.batchnorm._BatchNorm,
            _InstanceNorm=nn.modules.instancenorm._InstanceNorm)
    _package("mmcv.runner", BaseModule=BaseModule, Sequential=nn.Sequential,
             force_fp32=plain_decorator, auto_fp16=plain_decorator)
    _module("mmcv.runner.base_module", BaseModule=BaseModule,
            Sequential=nn.Sequential, ModuleList=nn.ModuleList)

    _package("mmdet")
    _package("mmdet.models", DETECTORS=detector, HEADS=head, LOSSES=regs["LOSSES"],
             BaseDetector=BaseModule, build_backbone=lambda cfg: build_from_cfg(cfg, backbone),
             build_head=lambda cfg: build_from_cfg(cfg, head),
             build_neck=lambda cfg: build_from_cfg(cfg, neck))
    _module("mmdet.models.builder", BACKBONES=backbone, NECKS=neck, LOSSES=regs["LOSSES"])
    _package("mmdet.models.backbones")
    _package("mmdet.models.necks")
    utils = _package("mmdet.models.utils")
    _package("mmdet.core", reduce_mean=unavailable)
    _package("mmdet.core.bbox")
    _module("mmdet.core.bbox.builder", BBOX_CODERS=coder, BBOX_SAMPLERS=sampler)

    def dependency(name, filename):
        return _load(name, root / "deps" / filename, dependency_hashes[filename])

    cnn.ConvModule = dependency("mmcv.cnn.bricks.conv_module", "conv_module.py").ConvModule
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Fail to import.*MultiScaleDeformableAttention")
        dependency("mmcv.cnn.bricks.transformer", "transformer.py")
    utils.ResLayer = dependency("mmdet.models.utils.res_layer", "res_layer.py").ResLayer
    dependency("mmdet.models.backbones.resnet", "resnet.py")
    dependency("mmdet.models.necks.fpn", "fpn.py")

    _package("projects")
    plugin = "projects.mmdet3d_plugin"
    for section in ("", ".core", ".ops", ".models", ".models.detection3d"):
        _package(plugin + section)
    _module(plugin + ".ops.deformable_aggregation_ext",
            deformable_aggregation_forward=cpu_aggregation,
            deformable_aggregation_backward=unavailable)

    def publisher(rel, package=False):
        path = rel.removesuffix(".__init__")
        filename = f"projects/mmdet3d_plugin/{rel.replace('.', '/')}.py"
        return _load(f"{plugin}.{path}", root / "official" / filename,
                     publisher_hashes[filename], package=package)

    for part in (
        "core.box3d", "ops.deformable_aggregation", "ops.__init__",
        "models.grid_mask", "models.blocks", "models.instance_bank",
        "models.detection3d.decoder", "models.detection3d.detection3d_blocks",
        "models.sparse4d_head", "models.sparse4d",
    ):
        publisher(part, package=part.endswith(".__init__"))

    return SimpleNamespace(detector=detector)
