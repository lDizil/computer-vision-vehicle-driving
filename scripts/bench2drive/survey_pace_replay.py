"""Survey a fixed causal recording; never writes or replaces a controller reply."""

import argparse
from dataclasses import asdict,replace
from hashlib import sha256
import json
from math import atan2
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2

if not __debug__:
    raise RuntimeError('This evidence runner requires the frozen source/hash checks under Python assertions')

from carla_adapter import SensorHistory
from carla_wire import ControlReply
from reactive_occlusion_world import OcclusionWireWorld
from reactive_wire_world import OBSERVATION_STRIDE_TICKS, REAR_AXLE_IN_ACTOR_UE_M, _describe
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate,CandidateSet
from hybrid_drive.contracts.trajectory import Pose2D,Trajectory
from hybrid_drive.experiments.pace_visibility import observe_binocular_rays,survey_candidate


# Frozen after the native trace audit, before reading any binocular visibility.
_AUDIT_SHA256 = 'e81e484ec6643990d7ceabc9407a3c8137f6d3b7acfb4c27766003ce7d9b987e'
_TRACES = {
    'occluded-exit-forward-surface-lab':
        ('8f99ffed86fa63987c884d98dbc40f5d56105117e40dacfcde250ae39e2954d6', (6.0, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.0)),
    'occluded-hold-forward-surface-lab':
        ('f7801db7bea55923027e9091c2517991a5dd5e56fc707906d23d786babeee767', (6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.0)),
    'clear-exit-fast':
        ('0df30e474d0e37f2999ea7e2ec43ec2ce3534320444b0a936e0260298ba95a9c', (6.0, 8.5, 9.5, 10.5, 12.0)),
}
_CANDIDATES=('maintain','ease_forward','accelerate')


def normalize(packet):
    return json.loads(json.dumps(_describe(packet)))


def ready_from_record(audit,pair):
    snap=pair.current.low
    pose=snap.ego_to_world
    reference=Pose2D(float(pose[0,3]),float(pose[1,3]),atan2(pose[1,0],pose[0,0]))
    candidates=tuple(Candidate(key,Trajectory(tuple((x,0.,0.) for x in audit['candidates'][key]['x']),.5))
                     for key in audit['final_order'])
    plan=CandidateSet('metric-proposals:'+audit['forecast_hash'],snap.snapshot_id,snap.ref_time_us/1e6,
                      reference,candidates)
    if plan.candidates_hash!=audit['plan_sha256']:
        raise ValueError('Reconstructed plan differs from frozen native plan')
    return SimpleNamespace(current=snap,plan=plan,motion=EgoMotion(**audit['motion']))


def replay(root, arm, where):
    path=root/('handover-'+arm+'.json')
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=_TRACES[arm][0]:
        raise ValueError(f'Trace bytes do not match the frozen input for {arm}')
    receipt=json.loads(raw)
    session=receipt['prehistory_camera']['session']
    world=OcclusionWireWorld(arm.split('-forward')[0].removesuffix('-fast'),session=session,
                             approach='long',camera_profile='near_stereo')
    world._ego.x_m=-2.5
    world._ego.speed_mps=5.
    world._approach=replace(world._approach,exit_tick=world._approach.exit_tick+OBSERVATION_STRIDE_TICKS,
                            deadline_ticks=world._approach.deadline_ticks+OBSERVATION_STRIDE_TICKS)
    hs=SensorHistory(session=session,rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M,
                     pinhole_verified=True,camera_profile='near_stereo')
    lead=world.observe()
    assert normalize(lead)==receipt['prehistory_camera']
    assert hs.accept(lead).previous is None
    world.apply_reply(lead,ControlReply(lead.stamp,lead.sha256,'candidate',(0.,0.,0.)))
    assert normalize(world.observe())==receipt['handover']
    observations=[]
    for row in receipt['trace']:
        packet=world.observe()
        assert normalize(packet)==row['observation']
        pair=hs.accept(packet)
        when=packet.stamp.sim_us/1e6-.5
        row_audit=where.get(when)
        if row_audit is not None:
            assert row_audit['source_sha256']==packet.sha256
            assert row['worker']['plan_sha256']==row_audit['plan_sha256']
            assert row['worker']['selected_id']==row_audit['selected_id']==row_audit['orig_worker']['selected_id']
            ready=ready_from_record(row_audit,pair)
            high=pair.current.high
            started=perf_counter()
            rays=observe_binocular_rays(high)
            took=perf_counter()-started
            started=perf_counter()
            close=observe_binocular_rays(high,near_range=True)
            close_took=perf_counter()-started
            paths=[]
            if rays is not None:
                for key in _CANDIDATES:
                    res=survey_candidate(ready,high,rays,key,check_ground_hypothesis=True)
                    if res is None:
                        continue
                    merged=survey_candidate(ready,high,rays,key,near_field=close)
                    paths.append(asdict(res)|{'all_samples_matched_beyond':res.all_samples_matched_beyond,
                        'with_near_range':asdict(merged)|{'all_samples_matched_beyond':merged.all_samples_matched_beyond}})
            observations.append({'t_s':when,'pose_x_m':float(high.ego_to_world[0,3]),'wire_sha256':packet.sha256,
                                 'baseline_selected':row['worker']['selected_id'],'stereo_wall_s':took,
                                 'near_stereo_wall_s':close_took,
                                 'high_sha256':high.content_sha256,'surveys':paths})
        prior=row['reply']
        assert prior['source_sha256']==packet.sha256
        reply=ControlReply(packet.stamp,prior['source_sha256'],prior['status'],tuple(prior['control']))
        assert world.apply_reply(packet,reply)==row['applied_ticks']
        assert normalize(world.observe())==row['next_observation']
    assert len(observations)==len(where)
    return {'arm':arm,'trace_sha256':sha256(raw).hexdigest(),'observations':observations}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces',required=True,type=Path)
    parser.add_argument('--native-plans',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    raw=args.native_plans.read_bytes()
    if sha256(raw).hexdigest()!=_AUDIT_SHA256:
        raise ValueError('Native audit bytes do not match the frozen input')
    audit={k:{} for k in _TRACES}
    for l in raw.splitlines():
        row=json.loads(l)
        if row['label'] in audit and row['t'] in _TRACES[row['label']][1]:
            if row['t'] in audit[row['label']]:
                raise ValueError('Repeated native plan in the frozen window')
            audit[row['label']][row['t']]=row
    if any(tuple(sorted(audit[k]))!=_TRACES[k][1] for k in _TRACES):
        raise ValueError('Incomplete native plan window')
    rows=[replay(args.traces,arm,audit[arm]) for arm in _TRACES]
    content={'schema':'mv-pace-binocular-survey-v1','native_audit_sha256':sha256(raw).hexdigest(),
             'scope':'no control, stereo range matches and unresolved approach samples only',
             'arms':rows}
    with args.output.open('x') as f:
        json.dump(content,f,sort_keys=True,allow_nan=False,indent=2)


if __name__=='__main__':
    main()
