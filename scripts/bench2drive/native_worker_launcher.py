#!/usr/bin/python3 -I
"""Launch the pinned offline model worker or inspect its local bundle."""

import argparse
import json
import os
from pathlib import Path
import platform
import stat
import sys
import tempfile

# Isolated Python deliberately ignores both PYTHONPATH and the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

from native_worker_factory import (
    ALIGNMENT_PATH, FACTORY, FACTORY_PATH, MANIFEST_ENV, MANIFEST_SHA_ENV, WORKER_PATH,
    checked_source, read_manifest, verify_repository_sources,
)


_SANDBOX = "/usr/bin/sandbox-exec"
_BWRAP = "/usr/bin/bwrap"
_CUDA_DINO_DEVICE_NODES = ("/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm")
_WORKER_OPTIONS = frozenset((
    "--session", "--rear-axle-in-actor-ue-m", "--pinhole-verified", "--reply-budget-s", "--slow-budget-s",
    "--same-frame-wait-s", "--paused-simulator", "--slow-mode", "--surface-lab-delivery-lag-s",
    "--camera-profile", "--stereo-restart", "--trace-frames", "--study-mode", "--study-audit-frame", "--study-seed", "--study-review-poll", "--study-capture-bank", "--steering-calibration",
    "--steering-max-command", "--longitudinal-calibration", "--clear-history-on-gap", "--study-threshold",
    "--limit-slow-forward-effort",
))
_SPARSE_DEPS = ("conv_module.py", "fpn.py", "resnet.py", "res_layer.py", "transformer.py")
_SPARSE_OFFICIAL = (
    "projects/configs/sparse4dv3_temporal_r50_1x8_bs6_256x704.py",
    *("projects/mmdet3d_plugin/" + path + ".py" for path in (
        "core/box3d", "ops/deformable_aggregation", "ops/__init__", "models/grid_mask", "models/blocks",
        "models/instance_bank", "models/detection3d/decoder", "models/detection3d/detection3d_blocks",
        "models/sparse4d_head", "models/sparse4d",
    )),
)
_SYSTEM_PREFIXES = tuple(map(Path, (
    "/opt/homebrew/Cellar", "/Library/Frameworks", "/Library/Developer/CommandLineTools", "/usr", "/opt",
)))
_PREFLIGHT = """
import json
from carla_live_worker import _wire_stdout, load_object_time
from native_worker_factory import FACTORY, loaded_attestation
with _wire_stdout() as sink:
    load_object_time(FACTORY)
    sink.write((json.dumps(loaded_attestation(), indent=2, sort_keys=True) + '\\n').encode())
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--worker", action="store_true", help="serve the stamped camera/command wire on stdio")
    modes.add_argument("--preflight", action="store_true", help="load and attest to the real backend, without inference")
    modes.add_argument("--inventory", action="store_true", help="verify the local source and artifact layout without loading models")
    parser.add_argument("--manifest", type=Path, action="append", required=True, help="one absolute trusted manifest file")
    parser.add_argument("--scratch-parent", type=Path, action="append", help="new private per-run directory under this parent")
    args, worker_args = parser.parse_known_args(argv)
    if len(args.manifest) != 1 or len(args.scratch_parent or ()) > 1:
        parser.error("The launch manifest and scratch parent cannot be repeated")
    if worker_args and not args.worker:
        parser.error("Only --worker accepts worker arguments")
    if not _valid_worker_args(worker_args):
        parser.error("Use only the declared worker options; the launcher owns --factory")
    try:
        run(args, worker_args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, "native worker: {}\n".format(error))


def _valid_worker_args(arguments):
    flags = [value.split('=', 1)[0] for value in arguments if value.startswith('--')]
    return len(flags) == len(set(flags)) and set(flags) <= _WORKER_OPTIONS


def run(args, worker_args):
    path = args.manifest[0]
    manifest, digest = read_manifest(path)
    runtime = manifest["runtime"]
    linux = manifest.get("linux_candidate", False)
    cuda_dino = manifest.get("linux_cuda_dino", False)
    support = _host_status(platform.system(), platform.machine(), runtime, linux=linux, cuda_dino=cuda_dino)
    if not args.inventory and support not in (
            "eligible_platform", "explicit_linux_candidate", "explicit_linux_cuda_dino_diagnostic"):
        raise RuntimeError(_explain_host_failure(support))

    path = path.resolve(strict=True)
    repo = Path(manifest["repository"]).resolve(strict=True)
    verify_repository_sources(manifest)
    directories, artifacts = _read_scope(manifest, path, repo)
    initial = {
        "schema": "mv-native-worker-inventory-v1",
        "manifest_sha256": digest,
        "host": {"system": platform.system(), "machine": platform.machine()},
        "declared_runtime": runtime,
        "backend_eligibility": support,
        "model_loaded": False,
        "inference_run": False,
        "repository_sources_verified": len(manifest["repository_sources"]),
        "adapter_sources_verified": sorted(manifest["adapter_sources"]),
        "artifact_paths_present": len(artifacts) - 1,  # Exclude the launch manifest.
        "artifact_hashes": "verified on model load, not by inventory",
    }
    if args.inventory:
        print(json.dumps(initial, sort_keys=True))
        return

    python_path = Path(manifest["python"])
    if not python_path.is_file() or not os.access(str(python_path), os.X_OK):
        raise ValueError("Missing executable Python from the trusted launch manifest")
    parent = args.scratch_parent[0] if args.scratch_parent else None
    if parent is not None and (not parent.is_absolute() or not parent.is_dir() or parent.is_symlink()):
        raise ValueError("Expected an absolute local scratch parent directory")
    executable = _BWRAP if linux else _SANDBOX
    if not Path(executable).is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError(f"{executable} is required; the launcher will not run without isolation")
    cuda_nodes = _cuda_device_nodes() if cuda_dino else ()
    os.umask(0o077)
    scratch = Path(tempfile.mkdtemp(prefix="mv-native-worker-", dir=str(parent) if parent else None)).resolve()
    for name in ("home", "tmp", "cache", "pycache"):
        (scratch / name).mkdir()
    env = _clean_environment(repo, path, digest, scratch)
    if cuda_dino:
        env.update(CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID', NVIDIA_TF32_OVERRIDE='0')
    child_args = ["-B", "-P", "-s", "-u"]
    if args.preflight:
        child_args.extend(("-c", _PREFLIGHT))
    else:
        child_args.extend((str(repo / WORKER_PATH), *worker_args, "--factory", FACTORY))
    command = (_linux_command(directories, artifacts, scratch, python_path, child_args, cuda_nodes=cuda_nodes) if linux else
               [_SANDBOX, "-p", _darwin_profile(directories, artifacts, scratch), str(python_path), *child_args])
    print("MV_NATIVE_WORKER " + json.dumps({"manifest_sha256": digest, "scratch": str(scratch),
                                            "host_profile": support,
                                            **({"cuda_device_nodes": cuda_nodes} if cuda_dino else {})}, sort_keys=True),
          file=sys.stderr, flush=True)
    # Keep one supervised PID: FrameSupervisor terminates its direct child, not a process group.
    os.chdir(str(scratch))
    os.execve(executable, command, env)


def _host_status(system, machine, runtime, *, linux=False, cuda_dino=False):
    if cuda_dino and not linux:
        return "unqualified_host"
    if linux:
        if system != 'Linux' or machine not in ('x86_64','amd64'):
            return "unqualified_host"
        status = "explicit_linux_cuda_dino_diagnostic" if cuda_dino else "explicit_linux_candidate"
    else:
        if system != "Darwin" or machine != "arm64":
            return "unqualified_host"
        status = "eligible_platform"
    return status if (runtime["system"],runtime["machine"]) == (system,machine) else "manifest_host_mismatch"


def _explain_host_failure(status):
    if status == "manifest_host_mismatch":
        return "The declared model runtime does not match the selected host profile"
    return ("The qualified profile is Darwin/arm64; use --inventory on other hosts. "
            "Linux launch is not qualified: request the explicit isolated amd64 CPU candidate for qualification")


def _read_scope(manifest, path, repo):
    model = Path(manifest["model_base"]).resolve(strict=True)
    sparse = Path(manifest["sparse4d_runtime"]).resolve(strict=True)
    scope = [repo / "src", (repo / WORKER_PATH).parent, *_python_roots(manifest)]
    artifacts = [path]
    enumeration = [sparse]
    # The vision/language declaration is itself hash-bound; grant each listed file
    # and directory enumeration, not the model base or cache roots.
    entry = model / ALIGNMENT_PATH
    alignment = json.loads(checked_source(entry, manifest["model_assets"][ALIGNMENT_PATH]))
    for spec in alignment["models"].values():
        directory = entry.parent / _basename(spec["directory"])
        enumeration.append(directory)
        artifacts.extend(directory / _basename(leaf) for leaf in spec["files"])
    artifacts.extend(model / name for name in manifest["model_assets"])
    for entry in manifest["adapter_sources"].values():
        source = Path(entry["path"]).resolve(strict=True)
        if source != Path(entry["path"]):
            raise ValueError("Pinned adapter source must not follow symlinks")
        checked_source(source, entry["sha256"])
        artifacts.append(source)
    for name in ("native.py", "compat.py", "source.json"):
        checked_source(sparse / name, manifest["sparse4d_assets"][name])
    checkpoint = sparse / "official.pth"
    if checkpoint.stat().st_size != manifest["sparse4d_assets"]["checkpoint_size"]:
        raise ValueError("The independent detector checkpoint size changed")
    artifacts.extend(sparse / name for name in ("native.py", "compat.py", "source.json", "official.pth"))
    artifacts.extend(sparse / "deps" / name for name in _SPARSE_DEPS)
    artifacts.extend(sparse / "official" / name for name in _SPARSE_OFFICIAL)
    if "replacement_boxes" in manifest:
        artifacts.append(Path(manifest["replacement_boxes"]["checkpoint"]))
    if any(not entry.is_dir() or entry.resolve(strict=True) != entry for entry in (*scope, *enumeration)):
        raise ValueError("Expected explicit Python and source directories, without redirects")
    if any(entry.resolve(strict=True) != entry or not entry.is_file() for entry in artifacts):
        raise ValueError("Native artifacts must exist locally, without redirects")
    return tuple(dict.fromkeys(scope)), tuple(dict.fromkeys((*artifacts, *enumeration)))


def _basename(name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Unexpected artifact basename")
    return name


def _python_roots(manifest):
    path = Path(manifest["python"])
    venv = path.parent.parent.resolve(strict=True)
    roots = tuple(Path(root).resolve(strict=True) for root in manifest["python_read_roots"])
    executable = path.resolve(strict=True)
    if venv not in roots or not (venv / "pyvenv.cfg").is_file():
        raise ValueError("Select the real worker virtual environment, not a home or dataset root")
    for root in roots:
        if root == venv:
            continue
        if not (root in executable.parents and any(root == prefix or prefix in root.parents for prefix in _SYSTEM_PREFIXES)):
            raise ValueError("Additional Python read roots must be system roots containing the interpreter")
    return roots


def _clean_environment(repo, path, digest, scratch):
    return {
        MANIFEST_ENV: str(path),
        MANIFEST_SHA_ENV: digest,
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(scratch / "home"),
        "TMPDIR": str(scratch / "tmp"),
        "XDG_CACHE_HOME": str(scratch / "cache"),
        "PYTHONPYCACHEPREFIX": str(scratch / "pycache"),
        "PYTHONPATH": os.pathsep.join(map(str, ((repo / FACTORY_PATH).parent, repo / "src"))),
        "LC_ALL": "C",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
    }


def _darwin_profile(directories, artifacts, scratch):
    rules = " ".join(
        "({} {})".format(rule, json.dumps(str(path), ensure_ascii=False))
        for rule, paths in (("subpath", (*directories, scratch)), ("literal", artifacts)) for path in paths
    )
    run = json.dumps(str(scratch), ensure_ascii=False)
    return (
        "(version 1) (allow default) (deny network*)"
        " (deny file-write* (require-not (subpath {})))".format(run)
        + " (deny file-read-data (require-all (require-any (subpath \"/Users\") (subpath \"/private/tmp\")"
        " (subpath \"/private/var/folders\") (subpath \"/Volumes\")) (require-not (require-any {}))))".format(rules)
        + ' (deny file-read-data (regex #"/(labels|answers|evaluator-only|control120|\\.ssh|\\.aws)(/|$)")'
        ' (regex #"\\.(tgz|pkl|pickle)$"))'
    )



def _cuda_device_nodes():
    for node in _CUDA_DINO_DEVICE_NODES:
        path = Path(node)
        try:
            is_char = stat.S_ISCHR(path.lstat().st_mode)
        except OSError as error:
            raise RuntimeError("CUDA DINO requires the concrete NVIDIA device node {}".format(node)) from error
        if not is_char:
            raise RuntimeError("CUDA DINO requires a character device, without symlink: {}".format(node))
    return _CUDA_DINO_DEVICE_NODES


def _linux_command(directories, artifacts, scratch, python_path, child_args, *, cuda_nodes=()):
    # No host home, CARLA, evaluator results, or network is passed to the worker.
    # Only the opt-in diagnostic receives the three fixed CUDA device nodes.
    if cuda_nodes not in ((), _CUDA_DINO_DEVICE_NODES):
        raise ValueError("Unexpected device scope for the Linux worker")
    args = [_BWRAP, '--unshare-all', '--die-with-parent', '--new-session', '--proc', '/proc', '--dev', '/dev']
    for node in cuda_nodes:
        args.extend(('--dev-bind', node, node))
    for value in ('/usr/lib', '/usr/lib64', '/usr/share/zoneinfo', '/etc/ld.so.cache', '/etc/localtime'):
        if Path(value).is_file() or Path(value).is_dir():
            args.extend(('--ro-bind', value, value))
    for value in ('/lib','/lib64'):
        path = Path(value)
        if path.is_symlink():
            args.extend(('--symlink', os.readlink(value), value))
        elif path.is_dir():
            args.extend(('--ro-bind', value, value))
    # Pin a minimal Python distribution directory, not /usr or /opt as a whole.
    system = Path(python_path).resolve()
    paths = (*directories, *artifacts, system)
    for path in dict.fromkeys(paths):
        if not any(root != path and root in path.parents for root in directories):
            args.extend(('--ro-bind',str(path),str(path)))
    return [*args,'--bind',str(scratch),str(scratch),'--chdir',str(scratch),'--',str(python_path),*child_args]


if __name__ == "__main__":
    main()
