"""Check the official smoke callback evidence before a CARLA recorder review."""

import argparse
import json
from pathlib import Path

from study.diagnostics_io import file_sha256


SENSORS = {'CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0'}


def inspect(attempt):
    def records(path):
        with path.open(encoding='utf-8') as stream:
            return [json.loads(row) for row in stream]

    def read_worker(path):
        read = {'frames':{},'models':[]}
        with path.open(encoding='utf-8',errors='replace') as stream:
            for row in stream:
                if row.startswith('MV_FRAME_TRACE '):
                    frame = json.loads(row[len('MV_FRAME_TRACE '):])
                    key = frame['frame']
                    if key in read['frames']:
                        raise ValueError('Worker must emit only one result per captured frame')
                    read['frames'][key] = frame
                if row.startswith('MV_LOADED_MODEL '):
                    read['models'].append(json.loads(row[len('MV_LOADED_MODEL '):]))
        return read

    callback = records(attempt/'trace.jsonl')
    worker = read_worker(attempt/'worker.log')
    run, longest, last = 0, 0, None
    missing_next, next_changed, valid_command, bound = 0, 0, 0, 0
    for a,b in zip(callback, [*callback[1:],None]):
        f = a['frame_id']
        complete = a.get('sensor_count') == 9 and set(a.get('camera_sha256',{})) == SENSORS
        run = (run + 1 if last == f - 1 else 1) if complete else 0
        longest = max(longest, run)
        last = f
        raw = worker['frames'].get(f)
        if a.get('wire_sha256') is None or raw is None or raw['source_sha256'] != a['wire_sha256']:
            continue
        bound += 1
        if a['command']['kind'] != 'new_plan':
            continue
        valid_command += 1
        if b is None or b['frame_id'] != f + 1 or b.get('pose_xyz_rpy_ue') is None:
            missing_next += 1
        elif ((a['pose_xyz_rpy_ue'],a['motion_ue']) != (b['pose_xyz_rpy_ue'],b['motion_ue'])
                and a['camera_sha256'] != b.get('camera_sha256')):
            next_changed += 1
    rec = {str(p.relative_to(attempt)):file_sha256(p) for p in (attempt/'carla-recordings').glob('*.log') if p.is_file()}
    return {'schema_version':1,'scope':'callback_and_worker_only_not_physics_application',
            'consecutive_full_sensor_packets':longest,'total_callbacks':len(callback),'bound_worker_receipts':bound,
            'new_plan_bound_callbacks':valid_command,'bound_plans_with_pose_and_pixel_change_next_callback':next_changed,
            'bound_plans_missing_next_callback':missing_next,'model_receipts':worker['models'],
            'recorder_sha256':rec,'calibration_verified':False,'vehicle_state_feedback_verified':False,
            'next_observation_feedback_verified':False,
            'missing_proof':'Operator must verify recorder applied control, vehicle state, next RGB and measured rig; changes alone do not prove causation.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt',type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(inspect(args.attempt),indent=2,sort_keys=True,allow_nan=False))


if __name__ == '__main__':
    main()
