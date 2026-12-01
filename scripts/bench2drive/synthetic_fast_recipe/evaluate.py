"""Join frozen predictions to separate labels. Calibrate only DEV; then use TEST once."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from math import atan2, cos, degrees, hypot, sin
from statistics import mean, median

import numpy as np
import torch

from common import (ORIGIN_SHA, PROTOCOL, PROTOCOL_PATH, ROOT, configure_torch, local_guard, read_json,
                    read_tensors, sha_file, test_is_locked, write_json)
from dataset import load_targets
from hybrid_drive.fast.metric_bev import BevGrid
from hybrid_drive.fast import metric_forecast
from hybrid_drive.fast.metric_forecast import decode_boxes


PRIMARY = PROTOCOL['matching_xy_max_m']
SECONDARY = PROTOCOL['matching_secondary_xy_max_m']


def match(boxes, targets, radius):
    edges = [tuple((gi, d) for gi, b in enumerate(targets)
                   if (d := hypot(p.center_xyz[0] - b['center'][0], p.center_xyz[1] - b['center'][1])) <= radius)
             for p in boxes]

    @lru_cache(maxsize=None)
    def dp(i, used):
        if i >= len(edges):
            return 0, 0., ()
        best = dp(i + 1, used)
        for gi, distance in edges[i]:
            bit = 1 << gi
            if used & bit:
                continue
            ct, total, path = dp(i + 1, used | bit)
            # Lexicographic: maximize cardinality, then minimize error; stable final tie-break.
            best = min(best, (ct - 1, total + distance, ((i, gi, distance),) + path))
        return best

    return dp(0, 0)[2]


def error(p, t, distance, next_dt_s):
    w, length, h = (abs(u - v) for u, v in zip(p.size_wlh, t['size_wlh'], strict=True))
    err = {
        'xy_m': distance,
        'x_m': abs(p.center_xyz[0] - t['center'][0]),
        'y_m': abs(p.center_xyz[1] - t['center'][1]),
        'z_m': abs(p.center_xyz[2] - t['center'][2]),
        'width_m': w, 'length_m': length, 'height_m': h,
        'yaw_deg': abs(degrees(atan2(sin(p.yaw - t['yaw']), cos(p.yaw - t['yaw'])))),
        'velocity_xy_l2_mps': None,
        'zero_velocity_xy_l2_mps': None,
        'future_xy_m': None,
        'moving': False,
    }
    if t['future_center'] is not None:
        vx = (t['future_center'][0] - t['center'][0]) / next_dt_s
        vy = (t['future_center'][1] - t['center'][1]) / next_dt_s
        speed = hypot(vx, vy)
        err.update(
            velocity_xy_l2_mps=hypot(vx - p.velocity_xy[0], vy - p.velocity_xy[1]),
            zero_velocity_xy_l2_mps=speed,
            future_xy_m=hypot(t['future_center'][0] - p.center_xyz[0] - p.velocity_xy[0] * next_dt_s,
                              t['future_center'][1] - p.center_xyz[1] - p.velocity_xy[1] * next_dt_s),
            moving=speed > PROTOCOL['moving_speed_min_mps'],
        )
    return err


def report_errors(errors):
    fields = ('xy_m', 'x_m', 'y_m', 'z_m', 'width_m', 'length_m', 'height_m', 'yaw_deg',
              'velocity_xy_l2_mps', 'zero_velocity_xy_l2_mps', 'future_xy_m')
    values = {key: [e[key] for e in errors if e[key] is not None] for key in fields}
    moving = [e for e in errors if e['moving']]
    result = {
        'count': len(errors), 'velocity_count': len(values['velocity_xy_l2_mps']), 'moving_count': len(moving),
        'mean': {k: mean(v) if v else None for k, v in values.items()},
        'median': {k: median(v) if v else None for k, v in values.items()},
        'moving_mean': {k: mean(e[k] for e in moving) if moving else None
                        for k in ('velocity_xy_l2_mps', 'zero_velocity_xy_l2_mps', 'future_xy_m')},
    }
    return result


def detect_counts(detections, objects, tp):
    return {
        'objects': objects, 'detections': detections, 'tp': tp,
        'fp': detections - tp, 'fn': objects - tp,
        'precision': tp / detections if detections else None,
        'recall': tp / objects if objects else None,
        'f1': 2 * tp / (detections + objects) if detections + objects else 0.,
    }


def in_forward(box):
    x, y, _ = box.center_xyz
    corridor = PROTOCOL['forward_corridor']
    return corridor['x_range_m'][0] <= x <= corridor['x_range_m'][1] and abs(y) <= corridor['abs_y_max_m']


def in_near(box):
    return hypot(*box.center_xyz[:2]) <= PROTOCOL['near_ego_radius_m']


def compute(predictions, labels, supports, details=False):
    grid = BevGrid()
    detections = sum(map(len, predictions))
    objects = sum(len(t['boxes']) for t in labels)
    matched, strict_matched, per_kind, scenes = [], 0, defaultdict(Counter), []
    false = Counter()
    empty = Counter()
    all_metrics = {}
    supported = 0
    moving_label_count = 0
    for i, (found, label, support) in enumerate(zip(predictions, labels, supports, strict=True)):
        targets = label['boxes']
        any_possible = [grid.index(*box['center'][:2]) for box in targets]
        supported += sum(cell is not None and bool(support[cell]) for cell in any_possible)
        kind = label.get('scenario_kind', 'unknown')
        dt = label['next_dt_s']
        moving_label_count += sum(
            t['future_center'] is not None and hypot(t['future_center'][0] - t['center'][0],
                                                      t['future_center'][1] - t['center'][1]) / dt
            > PROTOCOL['moving_speed_min_mps'] for t in targets
        )
        matches = match(found, targets, PRIMARY)
        strict_matched += len(match(found, targets, SECONDARY))
        taken = {pi for pi, _, _ in matches}
        fp = [p for pi, p in enumerate(found) if pi not in taken]
        near = sum(in_near(p) for p in fp)
        forward = sum(in_forward(p) for p in fp)
        false.update(near=near, near_scenes=bool(near), forward=forward, forward_scenes=bool(forward))
        if not targets:
            empty.update(scenes=1, detections=len(found), any_fp_scenes=bool(fp), near=near,
                         near_scenes=bool(near), forward=forward, forward_scenes=bool(forward))
        per_kind[kind].update(scenes=1, gt=len(targets), detections=len(found), tp=len(matches),
                              exact_empty_scenes=not targets, near_fp=near, forward_fp=forward)
        paired = []
        for pi, gi, distance in matches:
            err = error(found[pi], targets[gi], distance, dt)
            matched.append(err)
            key = i, targets[gi]['instance_id']
            all_metrics[key] = err
            if details:
                paired.append({'prediction_id': found[pi].object_id, 'target_id': key[1], 'errors': err})
        if details:
            scenes.append({'index': i, 'scenario_kind': kind, 'detections': [asdict(box) for box in found],
                           'gt': targets, 'matches': paired,
                           'unmatched_near_ego': near, 'unmatched_forward_corridor': forward})
    metrics = {
        'scenes': len(labels),
        'objects_with_frustum_supported_center': supported,
        'moving_annotated_objects': moving_label_count,
        'primary_2m': detect_counts(detections, objects, len(matched)),
        'secondary_1m': detect_counts(detections, objects, strict_matched),
        'geometry_and_velocity_on_2m_matches': report_errors(matched),
        'false_positives': {k: false[k] for k in ('near', 'near_scenes', 'forward', 'forward_scenes')},
        'annotation_empty_scenes': {k: empty[k] for k in ('scenes', 'detections', 'any_fp_scenes', 'near',
                                                         'near_scenes', 'forward', 'forward_scenes')},
        'scenarios': {
            name: dict(detect_counts(c['detections'], c['gt'], c['tp']), scenes=c['scenes'],
                       annotation_empty_scenes=c['exact_empty_scenes'], near_fp=c['near_fp'], forward_fp=c['forward_fp'])
            for name, c in sorted(per_kind.items())
        },
    }
    if details:
        metrics['prediction_cases'] = scenes
    return metrics, all_metrics


def read_split(split, *, lock=None):
    path = ROOT / 'predictions' / f'{split}.safetensors'
    manifest_path = path.with_suffix('.json')
    p = read_json(manifest_path)
    fit = ROOT / 'fit.json'
    if (p['split'] != split or p['fit_sha256'] != sha_file(fit)
            or p['features']['protocol_sha256'] != sha_file(PROTOCOL_PATH)
            or p['baseline_weights_sha256'] != ORIGIN_SHA
            or p['fitted_weights_sha256'] != read_json(fit)['weights_sha256']):
        raise ValueError('Predictions do not match locked fit')
    if lock is not None and p['test_calibration_sha256'] != sha_file(ROOT / 'calibration.json'):
        raise ValueError('Predictions did not use the fixed DEV calibration')
    predictions = read_tensors(path, p['predictions_sha256'])
    labels, targets_sha = load_targets(split, p['features'])
    n = PROTOCOL['split_counts'][split]
    if predictions['visible'].shape != (n, 32, 32) or predictions['visible'].dtype != torch.bool:
        raise ValueError('Unexpected prediction support')
    source = {'predictions_sha256': p['predictions_sha256'], 'prediction_manifest_sha256': sha_file(manifest_path),
              'supervision_sha256': targets_sha, 'feature_sha256': p['features']['features_sha256'],
              'observations_sha256': p['features']['observations_sha256']}
    return predictions, labels, source


def box_lists(raw, model, threshold):
    grid = BevGrid()
    floor = PROTOCOL[model]['min_log_size']
    return tuple(
        decode_boxes((logit[None], reg[None]), vis, grid, threshold=threshold, log_size_floor=floor,
                     max_objects=PROTOCOL['decoder']['max_objects'])
        for logit, reg, vis in zip(raw[f'{model}_logit'], raw[f'{model}_regression'], raw['visible'], strict=True)
    )


def choose(curve):
    candidates = [m for m in curve if m['tp'] > 0]
    if not candidates:
        return None
    return max(candidates, key=lambda a: (a['f1'], a['precision'], -a['near_fp'], a['threshold']))['threshold']


def calibrate():
    p = ROOT / 'calibration.json'
    if p.exists():
        raise ValueError('Won’t replace the locked DEV calibration.')
    if (ROOT / 'observations' / 'test' / 'manifest.json').exists():
        raise ValueError('TEST was staged before DEV lock')
    raw, labels, evidence = read_split('dev')
    thresholds = PROTOCOL['dev_threshold_candidates']
    profiles = {}
    for model in ('baseline', 'fitted'):
        minimum = min(thresholds)
        decoded = box_lists(raw, model, minimum)
        curve = []
        for tau in thresholds:
            rounded = float(np.float32(tau))
            boxes = [tuple(p for p in found if p.confidence >= rounded) for found in decoded]
            metrics, _ = compute(boxes, labels, raw['visible'])
            curve.append({'threshold': tau, **metrics['primary_2m'],
                          'near_fp': metrics['false_positives']['near'],
                          'empty_scene_fp': metrics['annotation_empty_scenes']['detections']})
        best = choose(curve)
        profiles[model] = {'threshold': best, 'curve': curve,
                           'metrics': compute(box_lists(raw, model, best), labels, raw['visible'])[0]
                           if best is not None else None}
        print(f'DEV {model}: {next((p for p in curve if p["threshold"] == best), None)}')
    stock = PROTOCOL['baseline']['stock_threshold']
    baseline, _ = compute(box_lists(raw, 'baseline', stock), labels, raw['visible'])
    fit_path = ROOT / 'fit.json'
    record = {
        'schema': 'mv-fast-synthetic-3d-head-dev-lock-v1',
        'protocol_sha256': sha_file(PROTOCOL_PATH),
        'fit_sha256': sha_file(fit_path),
        'fitted_weights_sha256': sha_file(ROOT / 'vision.safetensors'),
        'baseline_weights_sha256': ORIGIN_SHA,
        'baseline_stock_threshold': stock,
        'baseline_dev_threshold': profiles['baseline']['threshold'],
        'fitted_threshold': profiles['fitted']['threshold'],
        'selection': PROTOCOL['threshold_selection'],
        'dev': evidence,
        'baseline_stock_metrics': baseline,
        'dev_calibration_profiles': profiles,
        'decoder_source_sha256': sha_file(metric_forecast.__file__),
        'evaluator_source_sha256': sha_file(ROOT / 'evaluate.py'),
        'test_opened_during_calibration': False,
    }
    write_json(p, record)
    print(f'DEV lock: {sha_file(p)}')
    if record['fitted_threshold'] is None:
        raise ValueError('No true positive on DEV at any preregistered score threshold')


def evaluate_test():
    path = ROOT / 'test-evaluation.json'
    if path.exists():
        raise ValueError('Won’t retune/re-score an existing once-held-out TEST result.')
    lock = test_is_locked()
    if (lock['decoder_source_sha256'] != sha_file(metric_forecast.__file__)
            or lock['evaluator_source_sha256'] != sha_file(ROOT / 'evaluate.py')):
        raise ValueError('Decoder/scorer changed from the DEV lock')
    raw, labels, evidence = read_split('test', lock=lock)
    configs = {'baseline_stock': ('baseline', lock['baseline_stock_threshold']),
               'fitted_locked': ('fitted', lock['fitted_threshold'])}
    if lock['baseline_dev_threshold'] is not None:
        configs['baseline_dev_calibrated'] = ('baseline', lock['baseline_dev_threshold'])
    results = {}
    errors = {}
    for arm, (model, tau) in configs.items():
        detected = box_lists(raw, model, tau)
        stats, errors[arm] = compute(detected, labels, raw['visible'], details=True)
        results[arm] = {'threshold': tau, 'log_size_floor': PROTOCOL[model]['min_log_size'], **stats}
        print(f'TEST {arm} @ {tau}: {stats["primary_2m"]}; 1m: {stats["secondary_1m"]}; '
              f'near FP: {stats["false_positives"]}; empty: {stats["annotation_empty_scenes"]}')
    common = {}
    for baseline in configs.keys() - {'fitted_locked'}:
        paired = sorted(errors[baseline].keys() & errors['fitted_locked'].keys())
        common[baseline] = {
            'shared_matched_objects': len(paired),
            'baseline': report_errors([errors[baseline][k] for k in paired]),
            'fitted': report_errors([errors['fitted_locked'][k] for k in paired]),
        }
    fitted = results['fitted_locked']
    fitted_errors = fitted['geometry_and_velocity_on_2m_matches']
    moving = fitted_errors['moving_mean']
    write_json(path, {
        'schema': 'mv-fast-synthetic-3d-head-test-v1',
        'scope': 'one held-out procedurally generated causal RGB split; not a claim about a simulator/live traffic',
        'calibration_sha256': sha_file(ROOT / 'calibration.json'),
        'protocol_sha256': sha_file(PROTOCOL_PATH),
        'weights_sha256': lock['fitted_weights_sha256'],
        'baseline_weights_sha256': ORIGIN_SHA,
        'data': evidence,
        'configurations': results,
        'same_targets_matched_by_both': common,
        'fitted_guards': {
            'has_true_positive_matches': fitted['primary_2m']['tp'] > 0,
            'has_true_positive_moving_matches': fitted_errors['moving_count'] > 0,
            'mean_moving_velocity_error_below_zero_velocity_control': (
                moving['velocity_xy_l2_mps'] < moving['zero_velocity_xy_l2_mps']
                if moving['zero_velocity_xy_l2_mps'] is not None else None),
        },
    })
    print(f'TEST result: {sha_file(path)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('stage', choices=('dev', 'test'))
    args = parser.parse_args()
    local_guard()
    configure_torch()
    {'dev': calibrate, 'test': evaluate_test}[args.stage]()
