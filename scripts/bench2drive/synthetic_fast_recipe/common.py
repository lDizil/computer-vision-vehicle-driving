import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
NATIVE_MANIFEST_PATH = Path(os.environ["MV_FAST_NATIVE_PROFILE"])
NATIVE_MANIFEST = json.loads(NATIVE_MANIFEST_PATH.read_text())
MODEL_BASE = Path(NATIVE_MANIFEST['model_base'])
ORIGIN = MODEL_BASE / 'cache/fast-metric-stage2-v1/trial/heads/fit/vision.safetensors'
ORIGIN_SHA = NATIVE_MANIFEST['model_assets'][str(ORIGIN.relative_to(MODEL_BASE))]


def local_guard(*, deny_supervision=False):
    def audit(event, args):
        if event.startswith('socket.'):
            raise PermissionError(f'Offline process: {event}')
        if event == 'open' and deny_supervision and isinstance(args[0], (bytes, str)):
            path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
            forbidden = {'supervision', 'labels', 'answers', 'evaluator-only', 'control120'}
            if forbidden.intersection(path.parts):
                raise PermissionError('Sensor/prediction process may not open evaluator-only inputs')
    sys.addaudithook(audit)


def configure_torch():
    import torch

    torch.set_num_threads(PROTOCOL['torch_intraop_threads'])
    torch.set_num_interop_threads(PROTOCOL['torch_interop_threads'])
    if torch.get_num_threads() != 4:
        raise RuntimeError('Expected four CPU threads')
    torch.manual_seed(PROTOCOL['seed'])
    torch.use_deterministic_algorithms(True)
    return torch


def sha_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def write_tensors(path, tensors):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    save_file({key: value.contiguous() for key, value in sorted(tensors.items())}, str(temp))
    temp.replace(path)


def read_tensors(path, expected):
    from safetensors.torch import load_file

    if path.is_symlink() or sha_file(path) != expected:
        raise ValueError(f'Unexpected checksum for {path.name}')
    return load_file(str(path), device='cpu')


def split_args():
    from argparse import ArgumentParser

    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument('split', choices=tuple(PROTOCOL['split_counts']))
    return parser.parse_args().split


def test_is_locked():
    p = ROOT / 'calibration.json'
    fit = ROOT / 'fit.json'
    if not p.is_file() or not fit.is_file():
        raise ValueError('Freeze fitted weights and DEV calibration before looking at TEST.')
    lock = read_json(p)
    if (lock['protocol_sha256'] != sha_file(PROTOCOL_PATH)
            or lock['fit_sha256'] != sha_file(fit)
            or lock['fitted_weights_sha256'] != sha_file(ROOT / 'vision.safetensors')
            or lock['fitted_threshold'] is None):
        raise ValueError('TEST requires the locked fitted checkpoint and its DEV-only threshold.')
    return lock
