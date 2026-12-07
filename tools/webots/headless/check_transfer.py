"""Verify Linux model weights, captured RGB, next-tick controls, and pair prefix."""

import argparse
import csv
from hashlib import sha256
import json
from math import dist, isclose, isfinite
from pathlib import Path


SENSORS = {'CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0','MV_GPS','MV_IMU','MV_ACCEL'}


def digest(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def receipt(attempt, episode, expected_manifest_sha):
    info = json.loads((attempt/'attempt.json').read_text())
    for name in ('trace.jsonl','referee.jsonl','evaluator.json','worker.log'):
        if info['artifacts'].get(name) != digest(attempt/name):
            raise ValueError(f'Artifact digest mismatch: {attempt.name}/{name}')
    trace = rows(attempt/'trace.jsonl')
    reference = {r['frame_id']:r for r in rows(attempt/'referee.jsonl')}
    worker, completions, launched, loaded = {}, {}, set(), []
    max_streak, streak, joins, feedback = 0, 0, 0, 0
    examples = []
    previous = None
    with (attempt/'worker.log').open(encoding='utf-8',errors='replace') as stream:
        for line in stream:
            if line.startswith('MV_LOADED_MODEL '):
                loaded.append(json.loads(line.partition(' ')[2]))
            if line.startswith('MV_SLOW_COMPLETION '):
                c = json.loads(line.partition(' ')[2]); key = c.get('request_id')
                if key in completions:
                    raise ValueError('Duplicate Slow completion in preserved worker log')
                completions[key] = c
            if line.startswith('MV_FRAME_TRACE '):
                entry = json.loads(line.partition(' ')[2]); frame = entry['frame']
                if frame in worker:
                    raise ValueError('Duplicate worker frame in preserved log')
                worker[frame] = entry
    for i, row in enumerate(trace):
        frame = row['frame_id']
        clocks_match = frame in reference and isclose(row['sim_time_s'],reference[frame]['sim_time_s'],abs_tol=1e-8)
        cameras = row.get('camera_sha256',{})
        full = row.get('sensor_count') == 9 and set(row.get('sensor_roster',())) == SENSORS and clocks_match
        full = full and set(cameras) == {s for s in SENSORS if s.startswith('CAM_')} and all(len(v)==64 for v in cameras.values())
        streak = (streak + 1 if previous == frame-1 else 1) if full else 0
        max_streak = max(max_streak, streak)
        previous = frame
        if i+1 == len(trace):
            continue
        following = trace[i+1]
        w = worker.get(frame)
        if (not w or w.get('source_sha256') != row.get('wire_sha256') or w.get('study_mode') != episode['mode']):
            continue
        if w.get('trigger') == 'launched' and w.get('slow_request_id'):
            launched.add(w['slow_request_id'])
        if not w.get('fast_choice_id'):
            continue
        joins += 1
        if (row['command']['kind'] != 'new_plan' or row.get('command_applied') is not True
                or row.get('next_sensor',{}).get('frame_id') != frame+1 or frame+1 not in reference
                or row['next_sensor'].get('camera_sha256') != following['camera_sha256']):
            continue
        control = w.get('control')
        readback = row.get('actuator_readback',{})
        expected = row['command'].get('values')
        if (not isinstance(control,list) or len(control)!=3 or expected != [control[1], control[2], control[0]]
                or not all(isclose(readback.get(name,float('inf')), val, rel_tol=0., abs_tol=1e-8)
                           for name,val in zip(('throttle','brake'), expected[:2]))):
            continue
        moved = dist(reference[frame]['ego_xyz_m'], reference[frame+1]['ego_xyz_m'])
        changed = sum(row['camera_sha256'][name] != following['camera_sha256'][name] for name in row['camera_sha256'])
        if moved > .001 and changed:
            feedback += 1
            if len(examples) < 3:
                examples.append({'frame':frame,'motion_m':moved,'changed_cameras':changed,
                                  'actuator':row['actuator_readback'],'fast_choice':w['fast_choice_id'],
                                  'selected':w.get('selected_id')})
    returned = [c for key,c in completions.items() if key in launched and c.get('status')=='returned'
                and all(type(c.get(t)) in (int,float) and isfinite(c[t]) for t in ('start_s','end_s'))
                and c['end_s'] >= c['start_s']]
    verified = len(loaded) == 1 and loaded[0].get('launch_manifest_sha256') == expected_manifest_sha
    return {'native_weights_verified': episode['native_weights_verified']=='True' and verified,
            'consecutive_sensor_packets':max_streak,'wire_joined_with_fast':joins,'applied_plans_with_motion':feedback,
            'slow_launches':len(launched),'slow_completion_records':len(returned),
            'unreturned_or_untimely_slow_records':len(launched)-len(returned),'example_feedback':examples,
            'terminal_reason':episode.get('terminal_reason'),'progress_m':float(episode['progress_m']),
            'wall_s':float(episode['duration_wall_s']),'new_plan_ticks':int(episode['new_plan_ticks'])}


def compare(root):
    run = root/'runs/qualification-ad'
    table = root/'qualification-ad-analysis'
    manifest_path = run/'manifest.json'
    expected = json.loads((run/'manifest-integrity.json').read_text())['manifest_sha256']
    summary = json.loads((table/'summary.json').read_text())
    if digest(manifest_path) != expected or summary['manifest_sha256'] != expected:
        raise ValueError('Transfer summary does not correspond to the frozen manifest')
    manifest = json.loads(manifest_path.read_text())
    linux = manifest['stand']['system']=='Linux' and manifest['stand']['local_renderer']=='xvfb-mesa-llvmpipe'
    with (table/'episodes.csv').open() as stream:
        arms = {e['mode']:receipt(run/e['path'],e,manifest['files']['worker_manifest']['sha256'])
                for e in csv.DictReader(stream) if e['status'] in {'completed','agent_failure'}}
    with (table/'pairs.csv').open() as stream:
        pairs = [p for p in csv.DictReader(stream) if p['comparison']=='D-A']
    prefix = len(pairs) == 1 and pairs[0]['prefix_status'] == 'verified'
    common = set(arms) == {'A','D'} and all(a['native_weights_verified'] and a['consecutive_sensor_packets'] >= 12
            and a['wire_joined_with_fast'] >= 2 and a['applied_plans_with_motion'] >= 1 for a in arms.values())
    slow = 'D' in arms and arms['D']['slow_launches'] >= 1 and arms['D']['slow_completion_records'] >= 1
    return {'scope':'webots_local_linux','manifest_sha256':expected,'status':'qualified' if linux and prefix and common and slow else 'incomplete',
            'same_fast_prefix_verified':prefix,'pair':pairs[0] if pairs else None,'arms':arms,
            'slow_request_returned':slow,'slow_measured_worked':slow,'note':'Model, wire and actuator qualification: not a success or contact-effect test.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    result=compare(args.evidence.resolve(strict=True))
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n')
    print(json.dumps({key:result[key] for key in ('status','same_fast_prefix_verified','slow_measured_worked')}))
    return 0 if result['status']=='qualified' else 2


if __name__ == '__main__':
    raise SystemExit(main())
