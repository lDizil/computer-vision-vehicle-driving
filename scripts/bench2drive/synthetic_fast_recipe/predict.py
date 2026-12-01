"""Head predictions from frozen observations only. No target access."""

import torch

from common import (ORIGIN, ORIGIN_SHA, PROTOCOL, PROTOCOL_PATH, ROOT, configure_torch, local_guard, read_json,
                    read_tensors, sha_file, split_args, test_is_locked, write_json, write_tensors)
from dataset import load_capture
from hybrid_drive.fast.metric_forecast import MetricForecastHead


@torch.no_grad()
def predict(split):
    if split not in ('dev', 'test'):
        raise ValueError('Only held-out prediction splits')
    local_guard(deny_supervision=True)
    configure_torch()
    lock = test_is_locked() if split == 'test' else None
    capture, manifest = load_capture(split)
    fit_path = ROOT / 'fit.json'
    fit = read_json(fit_path)
    if (fit['protocol_sha256'] != sha_file(PROTOCOL_PATH)
            or fit['warm_start_sha256'] != ORIGIN_SHA):
        raise ValueError('Unexpected fitting protocol or warm-start origin')
    if manifest['vision'] != fit['input']['vision'] or manifest['source_sha256'] != fit['input']['source_sha256']:
        raise ValueError('Held-out observations must use the same verified capture pipeline')
    w = fit['weights_sha256']
    if lock is not None and lock['fitted_weights_sha256'] != w:
        raise ValueError('TEST predictions must use the locked head')
    dest = ROOT / 'predictions' / f'{split}.safetensors'
    record = dest.with_suffix('.json')
    if dest.exists() or record.exists():
        raise ValueError(f'Won’t replace locked predictions for {split}.')
    tensors = {'visible': capture['visible']}
    for arm, path, digest in [('baseline', ORIGIN, ORIGIN_SHA), ('fitted', ROOT / 'vision.safetensors', w)]:
        head = MetricForecastHead(773)
        head.load_state_dict(read_tensors(path, digest), strict=True)
        head.eval().requires_grad_(False)
        outputs = [head(chunk.float()) for chunk in capture['features'].split(8)]
        tensors[f'{arm}_logit'] = torch.cat([logit for logit, _ in outputs])
        tensors[f'{arm}_regression'] = torch.cat([reg for _, reg in outputs])
    if any(not t.isfinite().all() for t in tensors.values()):
        raise ValueError('Nonfinite head output')
    write_tensors(dest, tensors)
    write_json(record, {
        'split': split, 'features': manifest,
        'predictions_sha256': sha_file(dest),
        'baseline_weights_sha256': ORIGIN_SHA, 'fitted_weights_sha256': w,
        'fit_sha256': sha_file(fit_path),
        'predict_source_sha256': sha_file(ROOT / 'predict.py'),
        'test_calibration_sha256': sha_file(ROOT / 'calibration.json') if lock is not None else None,
    })
    print(f'predicted {split}: {sha_file(dest)}')


if __name__ == '__main__':
    predict(split_args())
