"""Fit only the warm-started Fast 3D head on the TRAIN split."""

import argparse
import time

import numpy as np
import torch
from torch.nn import functional as F

from common import (ORIGIN, ORIGIN_SHA, PROTOCOL, PROTOCOL_PATH, ROOT, configure_torch, local_guard,
                    read_tensors, sha_file, write_json, write_tensors)
from dataset import load_capture, load_targets
from hybrid_drive.fast.metric_bev import BevGrid
from hybrid_drive.fast.metric_forecast import MetricForecastHead, raster_targets
from hybrid_drive.fast.scene_fast_runtime import OBJECT_WEIGHTS_SHA


def masked_huber(output, target, mask, beta):
    elementwise = F.smooth_l1_loss(output, target, beta=beta, reduction='none')
    return (elementwise * mask.unsqueeze(1)).sum() / (mask.sum().clamp_min(1) * output.shape[1])


def balanced_loss(output, target, visible):
    positive, moving, regression = target
    logits, prediction = output
    loss = PROTOCOL['loss']
    weights = loss['weights']
    probability = logits.sigmoid()
    pt = torch.where(positive, probability, 1. - probability)
    focal = F.binary_cross_entropy_with_logits(logits, positive.to(logits.dtype), reduction='none')
    focal = focal * (1. - pt).pow(loss['focal_gamma'])
    negatives = visible & ~positive
    neg_focal = focal.masked_fill(~negatives, 0.)
    hard = neg_focal.flatten(1).topk(loss['per_scene_top_k_negatives'], sorted=False).values
    terms = torch.stack((
        (focal * positive).sum() / positive.sum().clamp_min(1),
        hard.mean(),
        neg_focal.sum() / negatives.sum().clamp_min(1),
        masked_huber(prediction[:, :8], regression[:, :8], positive, loss['huber_beta']),
        masked_huber(prediction[:, 8:], regression[:, 8:], moving, loss['huber_beta']),
    ))
    return terms @ logits.new_tensor([weights[name] for name in (
        'positive_focal', 'hard_negative_focal', 'all_negative_focal', 'box_regression', 'velocity_regression',
    )]), terms


def fit(reproduce=False):
    local_guard()
    configure_torch()
    start = time.perf_counter()
    dest = ROOT / 'reproduction' if reproduce else ROOT
    weights_path, record_path = dest / 'vision.safetensors', dest / 'fit.json'
    if weights_path.exists() or record_path.exists():
        raise ValueError('Won’t replace the locked fit.')
    if OBJECT_WEIGHTS_SHA != ORIGIN_SHA:
        raise ValueError('Native baseline must match the installed Fast pin')
    capture, manifest = load_capture('train')
    labels, targets_sha = load_targets('train', manifest)
    features, visible = capture['features'], capture['visible']
    grid = BevGrid()
    rasters = [raster_targets(frame, v.numpy(), grid) for frame, v in zip(labels, visible, strict=True)]
    targets = tuple(torch.from_numpy(np.stack(arrays)) for arrays in zip(*rasters, strict=True))
    has_positive, has_velocity, _ = targets
    if not has_positive.any() or not has_velocity.any():
        raise ValueError('Training must supervise actual boxes and velocities')
    head = MetricForecastHead(773)
    head.load_state_dict(read_tensors(ORIGIN, ORIGIN_SHA), strict=True)
    head.train()
    h = PROTOCOL['optimizer']
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=h['base_lr'], weight_decay=h['weight_decay'], betas=tuple(h['betas']),
        eps=h['eps'], foreach=h['foreach'],
    )
    epochs = PROTOCOL['epochs']
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=h['min_lr'])
    rng = torch.Generator(device='cpu').manual_seed(PROTOCOL['seed'])
    history = []
    for epoch in range(1, epochs + 1):
        loss_total = 0.
        accumulated = np.zeros(5, np.float64)
        batches = torch.randperm(features.shape[0], generator=rng).split(PROTOCOL['batch_size'])
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            output = head(features[indices].float())
            loss, terms = balanced_loss(output, tuple(t[indices] for t in targets), visible[indices])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            loss_total += loss.item()
            accumulated += terms.detach().numpy()
        entry = {
            'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], 'batches': len(batches),
            'train_loss': loss_total / len(batches),
            'loss_terms': dict(zip(('positive_focal', 'hard_negative_focal', 'all_negative_focal',
                                    'box_regression', 'velocity_regression'), accumulated / len(batches), strict=True)),
        }
        history.append(entry)
        schedule.step()
        print(f'fit epoch {epoch}/{epochs}: train_loss={entry["train_loss"]:.5f}, '
              f'lr={entry["lr"]:.6g}, elapsed={time.perf_counter()-start:.1f}s')
    head.eval().requires_grad_(False)
    if sum(p.numel() for p in head.parameters()) <= 0 or any(not p.isfinite().all() for p in head.parameters()):
        raise ValueError('Expected finite fitted weights')
    write_tensors(weights_path, head.state_dict())
    digest = sha_file(weights_path)
    if digest == ORIGIN_SHA:
        raise ValueError('Fitting did not change the weights')
    if reproduce and digest != sha_file(ROOT / 'vision.safetensors'):
        raise ValueError('Deterministic replay did not yield an identical checkpoint')
    write_json(record_path, {
        'schema': 'mv-fast-synthetic-3d-head-fit-v1',
        'policy': 'research on procedurally generated causal RGB; not on-road validation',
        'protocol_sha256': sha_file(PROTOCOL_PATH),
        'weights_sha256': digest,
        'warm_start_sha256': ORIGIN_SHA,
        'implementation_sha256': {name: sha_file(ROOT / name) for name in ('fit.py', 'dataset.py', 'capture.py', 'stage.py')},
        'input': manifest,
        'training_supervision_sha256': targets_sha,
        'training_annotated_objects': sum(len(frame['boxes']) for frame in labels),
        'training_annotation_empty_scenes': sum(not frame['boxes'] for frame in labels),
        'training_positive_pixels': int(has_positive.sum()),
        'training_velocity_pixels': int(has_velocity.sum()),
        'training_moving_pixels': int((((targets[2][:, 8:] * 8).square().sum(1).sqrt() >
                                        PROTOCOL['moving_speed_min_mps']) & has_velocity).sum()),
        'hyperparameters': PROTOCOL,
        'training': history,
    })
    print(f'fit complete: weights={digest} fit={sha_file(record_path)} {time.perf_counter()-start:.1f}s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--reproduce', action='store_true')
    fit(parser.parse_args().reproduce)
