"""Pinned native MV-66 model composition; no simulator and no data loaders."""

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from re import fullmatch
import sys
from types import ModuleType


FACTORY = "native_worker_factory:create_backend"
MANIFEST_ENV = "MV_NATIVE_WORKER_MANIFEST"
MANIFEST_SHA_ENV = "MV_NATIVE_WORKER_MANIFEST_SHA256"
WORKER_PATH = "scripts/bench2drive/carla_live_worker.py"
FACTORY_PATH = "scripts/bench2drive/native_worker_factory.py"
PACE_PATH = "src/hybrid_drive/experiments/pace_target_fast.py"
_MANIFEST_SCHEMA = "mv-native-object-time-launch-v1"
_SOURCE_LIMIT = 128 * 1024
ALIGNMENT_PATH = "assets/alignment-backbones-v1/alignment-model-sources.json"
_MODEL_ASSETS = (
    ALIGNMENT_PATH,
    "cache/fast-metric-stage2-v1/trial/heads/fit/fit.json",
    "cache/fast-metric-stage2-v1/trial/heads/fit/vision.safetensors",
    "cache/fast-ground-road-v1/trial/fit/fits/fit.json",
    "cache/fast-ground-road-v1/trial/fit/fits/ground_history.safetensors",
    "cache/paired-slow-v1/fit/results/fit.json",
    "cache/paired-slow-v1/fit/results/bridge-projector.safetensors",
)
_ADAPTERS = frozenset(("metric_observer", "metric_preprocessing", "native_cycle", "trace_runtime"))
_MANDATORY = frozenset((
    "schema", "repository", "model_base", "sparse4d_runtime", "python", "python_read_roots", "runtime",
    "repository_sources", "repository_head", "adapter_sources", "model_assets", "sparse4d_assets",
))
_OPTIONS = frozenset(("refine_braking", "reuse_adjacent_features", "replacement_boxes", "fast_pace_target_mps",
                      "linux_candidate", "mac_fast_component_mps", "linux_cuda_dino", "accelerated", "packed_detector"))
_LINUX_CUDA_DINO_PACKAGES = {"torch": "2.8.0+cu126", "torchvision": "0.23.0+cu126"}
ACCELERATION_SOURCES = (
    "src/hybrid_drive/fast/metric_bev.py",
    "src/hybrid_drive/fast/ground_road_projection.py",
    *("scripts/bench2drive/acceleration/" + name + ".py" for name in
      ("__init__", "fused", "packing", "runtime", "stream", "frame_ipc")),
)
_attestation = None


def read_manifest(path, expected_sha=None):
    """Verify the launch profile before it can affect the worker read scope."""
    path = _absolute(str(path))
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular local launch manifest")
    with path.open("rb") as stream:
        raw = stream.read(32 * 1024 + 1)
    if not raw or len(raw) > 32 * 1024:
        raise ValueError("Manifest is too large")
    digest = sha256(raw).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError("The launch manifest changed between launcher and worker")
    manifest = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_bad_constant)
    if (type(manifest) is not dict or not _MANDATORY <= manifest.keys() <= _MANDATORY | _OPTIONS
            or manifest["schema"] != _MANIFEST_SCHEMA):
        raise ValueError("Unexpected local launcher manifest")
    for name in ("repository", "model_base", "python", "sparse4d_runtime"):
        _absolute(manifest[name])
    roots = manifest["python_read_roots"]
    if type(roots) is not list or not 1 <= len(roots) <= 5:
        raise ValueError("Expected an explicit set of Python runtime directories")
    for root in roots:
        _absolute(root)
    runtime = manifest["runtime"]
    if (type(runtime) is not dict or set(runtime) != {"system", "machine", "python", "packages"}
            or not all(type(runtime[key]) is str and runtime[key] for key in ("system", "machine", "python"))
            or type(runtime["packages"]) is not dict or not runtime["packages"]
            or not all(type(value) is str and value and fullmatch(r"[A-Za-z0-9_.-]+", name)
                       for name, value in runtime["packages"].items())):
        raise ValueError("Expected an explicit package and interpreter profile")
    switches = ("refine_braking", "reuse_adjacent_features", "linux_candidate",
                "mac_fast_component_mps", "linux_cuda_dino", "accelerated", "packed_detector")
    if not all(type(manifest.get(name, False)) is bool for name in switches):
        raise ValueError("Native experimental switches must be booleans")
    if manifest.get("linux_cuda_dino"):
        if (not manifest.get("linux_candidate") or manifest.get("mac_fast_component_mps")
                or (runtime["system"], runtime["machine"]) not in {("Linux", "x86_64"), ("Linux", "amd64")}
                or any(runtime["packages"].get(name) != expected
                       for name, expected in _LINUX_CUDA_DINO_PACKAGES.items())):
            raise ValueError("CUDA DINO diagnostics require the isolated Linux amd64 cu126 package profile")
    if type(manifest["repository_head"]) is not str:
        raise ValueError("Expected a source revision note")
    sources = manifest["repository_sources"]
    if (type(sources) is not dict or not {WORKER_PATH, FACTORY_PATH} <= sources.keys()
            or not all(_relative(name).startswith(("src/hybrid_drive/", "scripts/bench2drive/"))
                       and _hex(value) for name, value in sources.items())):
        raise ValueError("Pin the repository worker and factory and restrict source names to code")
    if manifest.get("accelerated"):
        if (not (manifest.get("linux_cuda_dino") or manifest.get("mac_fast_component_mps"))
                or not manifest.get("reuse_adjacent_features")
                or not set(ACCELERATION_SOURCES) <= sources.keys()):
            raise ValueError("Acceleration requires pinned sources, feature reuse and a GPU profile")
        if manifest.get("linux_cuda_dino") and manifest.get("packed_detector") and "cupy-cuda12x" not in runtime["packages"]:
            raise ValueError("The packed CUDA detector requires a pinned CuPy runtime")
    elif manifest.get("packed_detector"):
        raise ValueError("The packed detector requires acceleration")
    if "fast_pace_target_mps" in manifest:
        value = manifest["fast_pace_target_mps"]
        if type(value) not in (int,float) or not .3<value<=8. or PACE_PATH not in sources:
            raise ValueError("The experimental pace target must be bounded and its source pinned")
    models = manifest["model_assets"]
    if type(models) is not dict or set(models) != set(_MODEL_ASSETS) or not all(map(_hex, models.values())):
        raise ValueError("Unexpected allowed model asset list")
    adapters = manifest["adapter_sources"]
    if type(adapters) is not dict or adapters.keys() != _ADAPTERS:
        raise ValueError("Unexpected allowed adapter list")
    for entry in adapters.values():
        if type(entry) is not dict or set(entry) != {"path", "sha256"} or not _hex(entry["sha256"]):
            raise ValueError("Expected a pinned adapter")
        _absolute(entry["path"])
    sparse = manifest["sparse4d_assets"]
    sparse_digests = {"checkpoint_sha256", "native.py", "compat.py", "source.json"}
    if (type(sparse) is not dict or set(sparse) != sparse_digests | {"checkpoint_size", "source_commit"}
            or not all(_hex(sparse[key]) for key in sparse_digests) or not _hex(sparse["source_commit"], 40)
            or type(sparse["checkpoint_size"]) is not int or not 0 < sparse["checkpoint_size"] < 1024**3):
        raise ValueError("Unexpected independent detector provenance")
    if "replacement_boxes" in manifest:
        replacement = manifest["replacement_boxes"]
        if (type(replacement) is not dict or set(replacement) != {"checkpoint", "sha256", "threshold", "log_size_floor"}
                or not _hex(replacement["sha256"])):
            raise ValueError("Unexpected replacement checkpoint profile")
        _absolute(replacement["checkpoint"])
    return manifest, digest


def _unique_object(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("Duplicate field in native launch manifest")
    return value


def _bad_constant(_name):
    raise ValueError("Nonfinite number in native launch manifest")


def _absolute(value):
    if type(value) is not str or '\0' in value:
        raise ValueError("Local launcher paths must be explicit and absolute")
    path = Path(value)
    if not path.is_absolute() or path == path.parent or ".." in path.parts:
        raise ValueError("Local launcher paths must be explicit and absolute")
    return path


def _relative(value):
    if not value or any(part in ('', '.', '..') for part in value.split('/')) or '\0' in value:
        raise ValueError("Pin model and repository paths below their declared roots")
    return value


def _hex(value, length=64):
    return type(value) is str and len(value) == length and fullmatch(r'[0-9a-f]+', value) is not None


def verify_repository_sources(manifest):
    root = Path(manifest["repository"]).resolve(strict=True)
    for relative, expected in manifest["repository_sources"].items():
        path = root / relative
        if path.resolve(strict=True) != path:
            raise ValueError("Repository sources must not redirect to another tree")
        checked_source(path, expected)


def create_backend():
    """Construct exactly one real model stack in a fresh worker process."""
    global _attestation
    if _attestation is not None:
        raise RuntimeError("Start a fresh process for another native worker")

    manifest, digest = read_manifest(os.environ[MANIFEST_ENV], os.environ[MANIFEST_SHA_ENV])
    verify_repository_sources(manifest)
    runtime = _verify_runtime(manifest["runtime"])

    import cv2
    import torch

    from hybrid_drive.adapters.sparse4d_boxes import CanonicalSparse4DObserver
    from hybrid_drive.experiments.curved_fast import CurvedFast
    from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid
    from hybrid_drive.neural.surround_features import SharedSurroundEncoder

    cuda_dino = manifest.get('linux_cuda_dino',False)
    if cuda_dino:
        runtime['cuda_dino'] = _setup_cuda_dino(torch)

    sources = manifest["adapter_sources"]
    linux = manifest.get("linux_candidate", False)
    mac_mps = manifest.get('mac_fast_component_mps',False)
    if linux != (runtime['system']=='Linux') or (mac_mps and runtime['system']!='Darwin'):
        raise RuntimeError('The factory must use the explicitly selected isolated host profile')
    observer = _load_source("metric_observer", sources["metric_observer"])
    trace = sources["trace_runtime"]
    preprocess = sources["metric_preprocessing"]
    if (trace["sha256"], preprocess["sha256"]) != (observer._TRACE_SHA, observer._PREP_SHA):
        raise ValueError("The manifest must preserve the observer's original source pins")
    observer._TRACE_PATH = Path(trace["path"])
    observer._PREP_PATH = Path(preprocess["path"])

    def load_traced_runtime():
        # Rebind only the verified adapter's absolute path. Its decoder trace,
        # canonical initialization and two-thread profile are unchanged.
        adapter = _load_source("_pinned_metric_trace_runtime", trace)
        adapter.BASE = Path(manifest["sparse4d_runtime"]).resolve(strict=True)
        return adapter.TracedRuntime(threads=2)

    observer._load_runtime = load_traced_runtime
    cycle = _load_source("native_cycle", sources["native_cycle"])
    cycle.BASE = Path(manifest["model_base"])
    cycle.CACHE = cycle.BASE / "cache"
    if linux:
        from hybrid_drive.neural.native_scene_backbones import load_native_scene_bridge

        # Archive has a native-cycle adapter importing the old Darwin entry.
        # Rebind only that verified module's loader, not its imported model
        # graph, artifact checks, model weights, or process-wide symbols.
        cycle.load_native_scene_bridge = lambda path: load_native_scene_bridge(
            path, linux_candidate=True, linux_cuda_dino=cuda_dino,
        )
    stack, bridge_sha, profile = cycle.load_native_cycle()
    stack.fast.refine_braking = manifest.get("refine_braking", False)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    original=stack.fast
    box_profile=manifest.get("replacement_boxes")
    if box_profile is not None:
        from hybrid_drive.fast.scene_fast_runtime import ReplacementBoxWeights
        artifact=ReplacementBoxWeights(Path(box_profile["checkpoint"]),box_profile["sha256"],
                                       box_profile["threshold"],box_profile["log_size_floor"])
        fast=original.with_replacement_boxes(artifact)
    else:
        fast=original
    planner = CurvedFast(fast)
    pace = manifest.get("fast_pace_target_mps")
    if pace is not None:
        from hybrid_drive.experiments.pace_target_fast import PaceTargetFast
        planner = PaceTargetFast(planner,pace)
    encoder = stack.encoder
    if mac_mps or cuda_dino:
        device = 'cuda:0' if cuda_dino else 'mps'
        if mac_mps and not torch.backends.mps.is_available():
            raise RuntimeError('Requested experimental DINO MPS device is not available in the isolated worker')
        patch = getattr(stack.encoder,'_patch_encoder')
        patch.to(device)

        def encode_accelerated(cpu_pixels):
            return patch(cpu_pixels.to(device)).cpu()

        suffix = 'cuda-dino-diagnostic' if cuda_dino else 'mps-diagnostic'
        encoder = SharedSurroundEncoder(encode_accelerated,encoder_id=stack.encoder._encoder_id+'-'+suffix,
                                         resize_wh=stack.encoder._resize_wh)
    backend = ObjectTimeHybrid(encoder, planner, stack.risk, stack.language,
                               CanonicalSparse4DObserver(stack.observer, build_frame_batch=lambda capture:
                                   observer._camera_batch(capture, stack.observer._prep)),
                               reuse_adjacent_features=manifest.get("reuse_adjacent_features", False),
                               feature_history_ticks=10 if manifest.get("accelerated") else 1)
    if manifest.get("accelerated"):
        from acceleration.runtime import install
        install(backend, "cuda" if cuda_dino else "mps", packed_detector=manifest.get("packed_detector", False))
        runtime["acceleration"] = "packed" if manifest.get("packed_detector") else "base"
    runtime["threads"] = {"torch_intraop": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
                          "opencv_requested": 1, "opencv_reported": cv2.getNumThreads()}
    _attestation = _describe_backend(backend, fast, manifest, runtime, bridge_sha, profile,
                                     vision_model=stack.encoder._patch_encoder.backbone)
    _attestation["launch_manifest_sha256"] = digest
    _attestation["active_box_profile"]=box_profile or "pinned-original"
    _attestation["reuse_adjacent_features"]=manifest.get("reuse_adjacent_features", False)
    _attestation["fast_pace_target_mps"]=pace
    _attestation['mac_fast_component_mps']=mac_mps
    _attestation['linux_cuda_dino']=cuda_dino
    print("MV_ADJACENT_FEATURES " + json.dumps(_attestation["reuse_adjacent_features"]), file=sys.stderr,flush=True)
    print("MV_BOX_PROFILE "+json.dumps(_attestation["active_box_profile"],sort_keys=True),file=sys.stderr,flush=True)
    print("MV_FAST_PACE_TARGET "+json.dumps(pace),file=sys.stderr,flush=True)
    return backend


def _setup_cuda_dino(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or torch.version.cuda != '12.6':
        raise RuntimeError('CUDA DINO requires exactly one isolated CUDA 12.6 device')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {'name': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)),
            'cuda_runtime': torch.version.cuda, 'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
            'tf32_cudnn': torch.backends.cudnn.allow_tf32, 'dtype': 'float32', 'feature_return_device': 'cpu'}


def loaded_attestation():
    if _attestation is None:
        raise RuntimeError("The real worker backend has not been loaded")
    return _attestation


def _verify_runtime(expected):
    from importlib.metadata import version

    actual = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {package: version(package) for package in expected["packages"]},
    }
    if actual != expected:
        raise RuntimeError(f"Native worker runtime does not match the manifest: {actual}")
    return actual


def checked_source(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular pinned source file: {path.name}")
    with path.open("rb") as stream:
        source = stream.read(_SOURCE_LIMIT + 1)
    if not 0 < len(source) <= _SOURCE_LIMIT or sha256(source).hexdigest() != expected:
        raise ValueError(f"Pinned source changed: {path.name}")
    return source


def _load_source(name, entry):
    if name in sys.modules:
        raise RuntimeError(f"Native adapter already present: {name}")
    path = Path(entry["path"])
    module = ModuleType(name)
    module.__file__ = str(path)
    source = checked_source(path, entry["sha256"])
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), vars(module))
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _describe_backend(backend,base_fast,manifest,runtime,bridge_sha,profile,*,vision_model):
    from hybrid_drive.experiments.frozen_transfer_protocol import FIT_SHA256
    from hybrid_drive.experiments.object_time_hybrid import TIMED_MODEL_VERSION
    from hybrid_drive.fast.scene_fast_runtime import OBJECT_FIT_SHA, OBJECT_WEIGHTS_SHA, ROAD_FIT_SHA, ROAD_WEIGHTS_SHA

    sparse = backend.observer.legacy_capture._runtime
    actual_sparse = {
        "native.py": sparse.pins["native_py_sha256"],
        "compat.py": sparse.pins["compat_py_sha256"],
        "source.json": sparse.pins["source_manifest_sha256"],
        "checkpoint_sha256": sparse.pins["checkpoint_sha256"],
        "checkpoint_size": sparse.pins["checkpoint_size"],
        "source_commit": sparse.pins["source_commit"],
    }
    actual_model = dict(zip(
        _MODEL_ASSETS,
        (profile["sources_sha256"], OBJECT_FIT_SHA, OBJECT_WEIGHTS_SHA,
         ROAD_FIT_SHA, ROAD_WEIGHTS_SHA, FIT_SHA256, bridge_sha),
        strict=True,
    ))
    if actual_sparse != manifest["sparse4d_assets"] or actual_model != manifest["model_assets"]:
        raise ValueError("The actual verified MV-66 artifacts do not match the manifest")
    models = {
        "dino": vision_model,
        "geometry_boxes": base_fast.box_head,
        "geometry_road": base_fast.road_head,
        "bridge": backend.risk,
        "pythia": backend.language.backbone,
        "independent_detector": sparse.base.detector,
    }
    devices = dict.fromkeys(models, 'cpu')
    if manifest.get('mac_fast_component_mps'):
        devices['dino'] = 'mps'
    if manifest.get('linux_cuda_dino'):
        devices['dino'] = 'cuda'
    if manifest.get("packed_detector"):
        devices["independent_detector"] = devices["dino"]
    for key,model in models.items():
        if model.training:
            raise RuntimeError(f'Expected a frozen {key} model')
        for name, parameter in model.named_parameters():
            expected = devices[key]
            if key == 'independent_detector' and name.startswith('depth_branch.'):
                # Sparse4D never evaluates the auxiliary training branch during inference.
                expected = 'cpu'
            if parameter.requires_grad or parameter.device.type != expected:
                raise RuntimeError(f'Expected frozen {key}.{name} on {expected}')
    if manifest.get("packed_detector"):
        devices["independent_detector_depth_branch"] = "cpu"
    return {
        "schema": "mv-native-object-time-preflight-v1",
        "status": "worker_factory_loaded",
        "factory": FACTORY,
        "backend": f"{type(backend).__module__}.{type(backend).__qualname__}",
        "timed_model_version": TIMED_MODEL_VERSION,
        "composition": {
            "encoder": type(backend.encoder).__qualname__,
            "fast": type(backend.fast).__qualname__,
            "base_fast": type(base_fast).__qualname__,
            "observer": type(backend.observer).__qualname__,
            "base_observer": type(backend.observer.legacy_capture).__qualname__,
        },
        "runtime": runtime | {"os_release": platform.release(),
                              "model_devices": devices, "model_device": "mixed" if any(dev != "cpu" for dev in devices.values()) else "cpu",
                              "linux_candidate": manifest.get("linux_candidate", False)},
        "models": {name: {"class": type(model).__qualname__, "parameters": sum(p.numel() for p in model.parameters())}
                   for name, model in models.items()},
        "source_sha256": {name: entry["sha256"] for name, entry in manifest["adapter_sources"].items()},
        "repository_head_note": manifest["repository_head"],
        "repository_sources_sha256": manifest["repository_sources"],
        "verified_model_assets": actual_model,
        "verified_alignment_backbones": profile["models"],
        "verified_sparse4d": sparse.pins,
        "inference_run": False,
    }
