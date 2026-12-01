"""Compare two real local runs without treating time or motion alone as a Slow effect."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def compare(a,b):
    for key in ('branch','manifest_sha256','physics_step_us','observation_stride_ticks',
                'handover_frame','prehistory_wire_frame','confirmed_sensor_ids'):
        if a[key]!=b[key]:
            raise ValueError(f'Unmatched run contract: {key}')
    if a['mode']!='fast' or b['mode'] not in ('forward-zone','timed'):
        raise ValueError('Compare the pinned Fast baseline with one implemented hybrid mode')
    ac={r['frame']:r for r in a['observations']}
    bc={r['frame']:r for r in b['observations']}
    first=None
    for left,right in zip(a['callbacks'],b['callbacks']):
        frame=left['frame']
        for key in ('frame','sim_us','before','renderer_sha256','external_prehistory','sampled'):
            if left[key]!=right[key]:
                raise ValueError(f'Unmatched causal prefix at frame {frame}: {key}')
        if left['applied_control']!=right['applied_control']:
            if left['external_prehistory'] or frame not in ac or frame not in bc:
                raise ValueError('Choices differed outside a licensed fresh sample')
            l,r=ac[frame],bc[frame]
            for key in ('camera_sha256','nav_pose_xyz_rpy_ue','nav_motion_ue','capture_us'):
                if l[key]!=r[key]:
                    raise ValueError(f'Unmatched sanctioned inference inputs: {key}')
            first={'frame':frame,'sim_us':left['sim_us'],'relative_us':
                   (frame-a['handover_frame'])*a['physics_step_us'],'before':left['before'],
                   'fast_control':left['applied_control'],'hybrid_control':right['applied_control'],
                   'fast_after':left['after'],'hybrid_after':right['after'],
                   'hybrid_worker':r['worker'],'fast_worker':l['worker']}
            following=next((k for k in sorted(ac.keys()&bc.keys()) if k>frame),None)
            if following is not None:
                first['first_common_next_capture']={'frame':following,
                    'fast_nav_xyz':ac[following]['nav_pose_xyz_rpy_ue'][:3],
                    'hybrid_nav_xyz':bc[following]['nav_pose_xyz_rpy_ue'][:3],
                    'changed_camera_names':[name for name,old in ac[following]['camera_sha256'].items()
                                            if old!=bc[following]['camera_sha256'][name]]}
            break
        if left['after']!=right['after']:
            raise ValueError(f'Plant changed independently of the applied command at frame {frame}')
    cutoff=min(len(a['callbacks']),len(b['callbacks']))
    if first is None and (len(a['callbacks'])!=len(b['callbacks']) or a['physics_terminal']!=b['physics_terminal']):
        raise ValueError('Different duration before any physical control change')
    return {'matched_prefix_or_overlap_ticks':first['frame'] if first else cutoff,
            'first_distinct_accepted_control':first,'fast_terminal':a['physics_terminal'],
            'hybrid_terminal':b['physics_terminal'],'fast_metrics':a['metrics'],'hybrid_metrics':b['metrics'],
            'fast_sampled_frames':a['exchanged_frames'],'hybrid_sampled_frames':b['exchanged_frames']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('fast',type=Path)
    p.add_argument('hybrid',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args(argv)
    raw_a,raw_b=(name.read_bytes() for name in (args.fast,args.hybrid))
    evidence=compare(json.loads(raw_a),json.loads(raw_b))
    evidence.update(fast_sha256=sha256(raw_a).hexdigest(),hybrid_sha256=sha256(raw_b).hexdigest())
    with args.output.open('x') as out:
        json.dump(evidence,out,allow_nan=False,sort_keys=True,indent=2)


if __name__=='__main__':
    main()
