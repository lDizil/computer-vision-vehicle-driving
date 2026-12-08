"""Join six-camera Webots qualification to setter, next-sensor and physics evidence."""

import argparse
from hashlib import sha256
import json
from math import cos, hypot, isclose, pi, sin, tan
from pathlib import Path


CAMERAS=('CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0')
NAV=('MV_GPS','MV_IMU','MV_ACCEL')
CONTROLS=('throttle','brake','steer_rad','gear')


def _rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(row) for row in f]


def _distance(a,b):
    return hypot(*(y-x for x,y in zip(a,b)))


def _front_markers(path):
    from PIL import Image
    import numpy as np

    with Image.open(path) as frame:
        rgb=np.asarray(frame.convert('RGB'),dtype=np.int16)
    r,g,b=rgb.transpose(2,0,1)
    masks=((r>130)&(r>g+65)&(r>b+65), (g>110)&(g>r+55)&(g>b+55), (b>130)&(b>r+65)&(b>g+60))
    out={}
    for key,mask in zip(('red','green','blue'),masks):
        y,x=np.where(mask)
        if len(x):
            out[key]={'pixels':len(x),'center_px':[float(np.median(x)),float(np.median(y))]}
    return out, rgb.shape[:2]


def _optics(attempt,lookup):
    indices=attempt/'images.jsonl'
    if not indices.is_file():
        return {}
    path_row=next((x for x in _rows(indices) if x['frame_id']==10 and x['camera']=='CAM_F0'),None)
    if path_row is None or 10 not in lookup:
        return {}
    image=(attempt/path_row['path']).resolve()
    if not image.is_relative_to(attempt.resolve()) or sha256(image.read_bytes()).hexdigest()!=path_row['sha256']:
        raise ValueError('Front calibration RGB asset changed after capture')
    r=lookup[10]
    if path_row['observation_sha256']!=r['observation_sha256'] or path_row['camera_sha256']!=r['camera_sha256']['CAM_F0']:
        raise ValueError('Front calibration RGB is not the selected sensor sample')
    markers, (height,width) = _front_markers(image)
    x,y,z, roll_ue,pitch_ue,yaw_ue=r['pose_xyz_rpy_ue']
    # ENU rear pose with the measured actual orientation. Project the known
    # world points for the center of the color targets, front stock mount
    # (2.45,0,1.29) from the rear axle, horizontal FOV pi/2.
    roll,pitch,yaw=(-roll_ue*pi/180.,pitch_ue*pi/180.,-yaw_ue*pi/180.)
    cr,cp,cy=cos(roll),cos(pitch),cos(yaw)
    sr,sp,sy=sin(roll),sin(pitch),sin(yaw)
    R=((cp*cy,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr),
       (cp*sy,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr),(-sp,cp*sr,cp*cr))
    focal=width/(2*tan(pi/4))
    for key,ty in (('red',2.3),('green',0.),('blue',-2.3)):
        world=(10.-x,ty+y,1.65-z)
        a,b,c=(sum(row[j]*p for row,p in zip(R,world)) for j in range(3))
        a-=2.45;c-=1.29
        if a<=0. or key not in markers:
            continue
        expected=[width*.5-focal*b/a,height*.5-focal*c/a]
        markers[key].update(expected_px=expected,residual_px=_distance(markers[key]['center_px'],expected))
    return {'frame_id':10,'markers':markers,'tested_camera':'CAM_F0',
            'note':'Front three-target projection only; side/rear optics still require separate measured targets.'}


def inspect(attempt):
    ticks=_rows(attempt/'trace.jsonl')
    proofs=_rows(attempt/'referee.jsonl')
    evaluator=json.loads((attempt/'evaluator.json').read_text(encoding='utf-8'))
    if evaluator.get('scope')!='webots_local_physics' or evaluator.get('scenario')!='calibration':
        raise ValueError('Calibration requires the frozen Webots landmark scenario')
    driver={r['frame_id']:r for r in ticks}
    referee={r['frame_id']:r for r in proofs}
    if len(driver)!=len(ticks) or len(referee)!=len(proofs):
        raise ValueError('Duplicate frame IDs in calibration evidence')
    current,last,full=0,None,0
    complete=[]
    model_state_finite=0
    for n,r in sorted(driver.items()):
        if (n in referee and set(r.get('sensor_roster',()))==set((*CAMERAS,*NAV))
                and r.get('sensor_count')==9 and set(r.get('camera_sha256',{}))==set(CAMERAS)
                and all(len(h)==64 for h in r['camera_sha256'].values())
                and isclose(r['sim_time_s'],referee[n]['sim_time_s'],abs_tol=1e-8,rel_tol=0.)):
            current=current+1 if last==n-1 else 1
            full=max(full,current)
            complete.append(n)
        else:
            current=0
        last=n
    matches=0
    motion=[]
    for n,r in sorted(driver.items()):
        if n not in referee or n+1 not in referee or n+1 not in driver or r.get('command_applied') is not True:
            continue
        sent,actual=r.get('actuator',{}),r.get('actuator_readback',{})
        exact_torque = set(sent)==set(actual)==set(CONTROLS) and all(
            isclose(sent[k],actual[k],abs_tol=1e-8,rel_tol=0.) for k in ('gear','throttle','brake'))
        steering_witness = exact_torque and abs(actual['steer_rad'])<=.75 and (
            abs(sent['steer_rad'])<1e-8 or actual['steer_rad']*sent['steer_rad']>0.)
        if not exact_torque or not steering_witness:
            raise ValueError('Applied command flag contradicts actuator readback')
        nxt=driver[n+1]
        if r.get('next_sensor',{}).get('frame_id')!=n+1 or r['next_sensor'].get('camera_sha256')!=nxt.get('camera_sha256'):
            raise ValueError('Applied command receipt contradicts next camera data')
        moved=_distance(referee[n]['ego_xyz_m'],referee[n+1]['ego_xyz_m'])
        sensor_motion=_distance(r['pose_xyz_enu'],nxt['pose_xyz_enu'])
        model_state_finite+=int(len(nxt['motion_ue'])==4)
        changed=[name for name in CAMERAS if r['camera_sha256'][name]!=nxt['camera_sha256'][name]]
        matches+=1
        if moved>.001 and sensor_motion>.001 and changed:
            motion.append({'frame':n,'next_frame':n+1,'motion_referee_m':moved,'motion_gps_m':sensor_motion,
                           'camera_changes':changed,'command':actual})
    return {'schema_version':1,'scope':'webots_local_physics_preflight','consecutive_full_sensor_packets':full,
            'number_of_full_sensor_packets':len(complete),'verified_next_tick_commands':matches,
            'steering_is_measured_readback_not_target_equality':True,
            'with_independent_motion_and_changed_camera':len(motion),'motion_examples':motion[:5],
            'next_tick_kinematic_readbacks':model_state_finite,'front_camera_optics':_optics(attempt,driver),
            'status':'qualified_for_local_pilot' if full>=12 and motion else 'incomplete',
            'notes':'Not CARLA: measured Webots cameras, control setters, next physics step and rendered feedback.'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    value=inspect(args.attempt.resolve())
    encoded=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if args.output is None:
        print(encoded,end='')
    else:
        with args.output.open('x',encoding='utf-8') as f:
            f.write(encoded)
    return 0 if value['status']=='qualified_for_local_pilot' else 2


if __name__=='__main__':
    raise SystemExit(main())
