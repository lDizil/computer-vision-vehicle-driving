"""Read hash-bound archived OpenScene poses/decisions; no external loads or CARLA data."""

import argparse
import csv
import hashlib
import json
from math import atan2, cos, isclose, isfinite, sin
from pathlib import Path
from zipfile import ZipFile

from study.diagnostics_io import canonical_sha256, file_sha256, write_json
from study.diagnostics_l2 import OFFSETS_S, l2_report


PINS = {
    'index.json': 'c14d70404a898f475d9523e9a7ea8810aea840e3c64f134964fbab53c9f27de4',
    'freeze/evaluator-only/target-plan.json': '6e618fdcda1e5025bbeb8dac20a3a3d0185612967bc8137657aea5353bcb0437',
    'blind-decisions.json': 'd2e665ec7dd59115774a598fdfbf7b204224c9532535490440deeb4e8a5e1983',
}
PREFIX = 'reports/hybrid-blind-66-v11/'
ARMS = ('fast', 'original_slow', 'dual_slow_unchecked', 'timed_hybrid', 'early_guarded')


def load(archive):
    with ZipFile(archive) as source:
        outputs = []
        for path, digest in PINS.items():
            name = PREFIX + path
            files = [entry for entry in source.infolist() if entry.filename == name]
            if len(files) != 1 or files[0].file_size > 16 * 1024 * 1024:
                raise ValueError(f'not a pinned archived file: {name}')
            raw = source.read(files[0])
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f'archived checksum mismatch: {name}')
            outputs.append(json.loads(raw))
        return outputs


def xyh(frame):
    mat = frame['ego_to_world']
    if len(mat) != 4 or any(len(row) != 4 for row in mat) or mat[3] != [0, 0, 0, 1]:
        raise ValueError('malformed archived homogeneous ego pose')
    x, y, theta = mat[0][3], mat[1][3], atan2(mat[1][0], mat[0][0])
    if not all(isfinite(x) for x in (x, y, theta)):
        raise ValueError('nonfinite archived ego placement')
    return x, y, theta


def freeze_inputs(index, targets, decisions):
    dataset = index['frames']
    by_token = {row['sample_token']: row for row in decisions['rows']}
    target_tokens = {row['annotations_target_clock'][0]['token'] for row in targets['rows']}
    if (len(by_token) != 66 or set(by_token) != {row['sample_token'] for row in index['anchors']}
            or target_tokens != set(by_token) or decisions['input_index_sha256'] != PINS['index.json']
            or decisions['future_annotations_used'] is not False):
        raise ValueError('archived observed, frozen target and decision cohorts do not match')
    windows, all_rows, max_clock_delta = [], {arm: [] for arm in ARMS}, 0
    for target in targets['rows']:
        current, *future = target['annotations_target_clock']
        token, ref_us = current['token'], current['timestamp_us']
        decision, pose = by_token[token], dataset[token]
        frame_id = canonical_sha256({'reference_source_sha256': PINS['index.json'], 'sample_token': token,
                                     'reference_pose': decision['plan_ref_pose']})
        if (decision['status'] != 'ok' or decision['ref_time_us'] != ref_us or pose['ref_time_us'] != ref_us
                or decision['plan_ref_time_s'] != ref_us / 1e6 or not (pose['recording'] == target['recording'] == decision['recording'])
                or any(not isclose(a, b, rel_tol=0., abs_tol=1e-8) for a,b in zip(xyh(pose), decision['plan_ref_pose'], strict=True))
                or [float(f['nominal_lag_us']) / 1e6 for f in future] != list(OFFSETS_S)):
            raise ValueError('archived pose/clock/decision binding mismatch')
        expected = {'window_id': token, 'observation_sha256': decision['snapshot_sha256'],
                    'coordinate_frame_sha256': frame_id}
        windows.append(expected)
        candidates = {c['candidate_id']: c for c in decision['candidates']}
        reference = None
        if all(slot['token'] in dataset for slot in future):
            points = []
            for t, slot in zip(OFFSETS_S, future, strict=True):
                frame = dataset[slot['token']]
                if frame['ref_time_us'] != slot['timestamp_us'] or frame['recording'] != target['recording']:
                    raise ValueError('target association does not identify a future pose from the same recording')
                clock_delta = abs(frame['ref_time_us'] - ref_us - round(t * 1e6))
                if clock_delta > targets['physical_clock_tolerance_us'] or frame['ref_time_us'] <= ref_us:
                    raise ValueError('target timestamp exceeds the frozen clock tolerance')
                max_clock_delta = max(max_clock_delta, clock_delta)
                x, y, _ = xyh(frame)
                points.append({'t_s': t, 'x_m': x, 'y_m': y})
            reference = {'source_sha256': PINS['index.json'], 'coordinate_frame_sha256': frame_id, 'points': points}
        x0, y0, theta = xyh(pose)
        for arm in ARMS:
            selected = decision['arms'][arm]
            if selected['status'] != 'candidate':
                raise ValueError('expected a selected archived plan')
            chosen = candidates[selected['selected_id']]
            if chosen['dt_s'] != .5 or len(chosen['poses']) != 5:
                raise ValueError('archived candidate does not cover all requested offsets')
            row = {**expected, 'reference': reference, 'prediction': {'coordinate_frame_sha256': frame_id,
                   'points': [{'t_s': t, 'x_m': x0 + x * cos(theta) - y * sin(theta),
                               'y_m': y0 + x * sin(theta) + y * cos(theta)}
                              for t, (x, y, _) in zip(OFFSETS_S, chosen['poses'], strict=True)]}}
            all_rows[arm].append(row)
    return windows, all_rows, max_clock_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    index, targets, decisions = load(args.archive)
    windows, all_rows, error_us = freeze_inputs(index, targets, decisions)
    protocol = {'schema_version': 1, 'scope': 'diagnostic', 'windows': windows,
                'reference_source': 'archived OpenScene Test observed ego poses from the frozen v11 index',
                'reference_sha256': PINS['index.json'], 'coordinate_system': 'xy_m of each archived OpenScene world frame'}
    args.output.mkdir()
    write_json(args.output / 'protocol.json', protocol)
    reports = {}
    for arm, rows in all_rows.items():
        with (args.output / f'{arm}-pairs.jsonl').open('x') as out:
            for row in rows:
                out.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        reports[arm] = l2_report(protocol, rows)
    manifest = {'schema_version': 1, 'scope': 'historical_open_loop_openscene_not_official_carla_a_to_d',
                'source_archive_sha256': file_sha256(args.archive), 'members_sha256': PINS,
                'reference_scope': 'the recorded human/vehicle path, not a normative best-action label',
                'max_clock_difference_us': error_us, 'timing_rule': 'physical poses at the nominal frozen annotation slots; no interpolation',
                'results': reports}
    write_json(args.output / 'summary.json', manifest)
    with (args.output / 'summary.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['arm', 'window_count', 'complete_windows', 'offset_s', 'samples', 'mean_l2_m'])
        for arm, report in reports.items():
            for offset in report['per_offset'] + [dict(t_s='all', **report['all_offsets'])]:
                writer.writerow([arm, len(windows), report['coverage_by_reason']['paired'], offset['t_s'],
                                 offset['samples'], offset['mean_l2_m']])


if __name__ == '__main__':
    main()
