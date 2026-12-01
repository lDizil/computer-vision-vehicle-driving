"""Matched local lockstep handover using one actual native worker per arm."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from carla_frame_supervisor import FrameSupervisor
from carla_wire import ControlReply, resolve_reply
from reactive_occlusion_world import OCCLUSION_BRANCHES, OcclusionWireWorld
from reactive_wire_world import FRAME_PERIOD_US, OBSERVATION_STRIDE_TICKS, REAR_AXLE_IN_ACTOR_UE_M, _describe


_SESSION='mv-paired-handover-v5'
_BINDING_FAILURES=frozenset(('deadline_expired','stale_frame','invalid_timing'))
_MODES=('fast','forward-surface-lab','forward-surface-viability-lab','forward-surface-sparse-lab')


def run(branch,mode,lag,launcher,manifest,log,*,exit_shift_ticks=0):
    if type(exit_shift_ticks) is not int or not -OBSERVATION_STRIDE_TICKS<=exit_shift_ticks<=OBSERVATION_STRIDE_TICKS:
        raise ValueError('The fixture permits at most one observation interval of crossing-time perturbation')
    if exit_shift_ticks and branch=='occluded-hold':
        raise ValueError('The no-exit control has no crossing time to vary')
    argv=[str(launcher),'--worker','--manifest',str(manifest),'--session',_SESSION,
          '--rear-axle-in-actor-ue-m',*map(str,REAR_AXLE_IN_ACTOR_UE_M),'--pinhole-verified',
          '--reply-budget-s','1.','--slow-budget-s','6.','--slow-mode',mode,'--camera-profile','near_stereo',
          '--trace-frames','--surface-lab-delivery-lag-s',str(lag)]
    world=OcclusionWireWorld(branch,session=_SESSION,approach='long',camera_profile='near_stereo')
    world._ego.x_m=-2.5
    world._ego.speed_mps=5.
    world._approach=replace(world._approach,exit_tick=world._approach.exit_tick+OBSERVATION_STRIDE_TICKS+exit_shift_ticks,
                            deadline_ticks=world._approach.deadline_ticks+OBSERVATION_STRIDE_TICKS)
    lead=world.observe()
    with log.open('xb') as diag:
        with FrameSupervisor(argv,cwd=manifest.parent,stderr_file=diag) as supervisor:
            init=supervisor.exchange(lead,deadline_s=monotonic()+30.)
            if (init.status!='no_decision' or supervisor.retired_reason is not None
                    or (init.stamp,init.source_sha256)!=(lead.stamp,lead.sha256)):
                raise RuntimeError('The real model did not acknowledge the expected causal history')
            world.apply_reply(lead,ControlReply(lead.stamp,lead.sha256,'candidate',(0.,0.,0.)))
            handover=world.observe()
            if abs(handover.navigation.pose_xyz_rpy_ue[0])>1.e-12 or handover.navigation.motion_ue!=(5.,0.,0.,0.):
                raise RuntimeError('The same launch pose and speed did not reproduce')
            packet=handover
            trace=[]
            while world.termination is None:
                before=monotonic()
                deadline=before+1.
                raw=supervisor.exchange(packet,deadline_s=deadline)
                received=monotonic()
                reply=resolve_reply(packet.stamp,packet.sha256,raw,received_s=received,deadline_s=deadline)
                row={'observation':_describe(packet),'reply':{'source_sha256':reply.source_sha256,
                    'session':reply.stamp.session,'frame':reply.stamp.frame,'sim_us':reply.stamp.sim_us,
                    'status':reply.status,'control':reply.control},'exchange_wall_s':received-before,
                    'retired_reason':supervisor.retired_reason,'applied_ticks':0,'next_observation':None}
                trace.append(row)
                if supervisor.retired_reason is not None or reply.status in _BINDING_FAILURES:
                    break
                row['applied_ticks']=world.apply_reply(packet,reply)
                packet=world.observe()
                row['next_observation']=_describe(packet)
    bind_trace(trace,log,mode)
    outcome=world.metrics()
    outcome['elapsed_after_handover_us']=outcome['elapsed_us']-OBSERVATION_STRIDE_TICKS*FRAME_PERIOD_US
    return {'schema':'mv-native-lockstep-shadow-v1','scenario':branch,'mode':mode,'delivery_lag_sim_s':lag,
            'exit_shift_ticks':exit_shift_ticks,
            'manifest_sha256':sha256(manifest.read_bytes()).hexdigest(),'history_camera':_describe(lead),
            'handover':_describe(handover),'trace':trace,'metrics':outcome}


def bind_trace(trace,log,mode):
    worker={}
    for line in log.read_text(errors='replace').splitlines():
        if not line.startswith('MV_FRAME_TRACE '):
            continue
        row=json.loads(line.removeprefix('MV_FRAME_TRACE '))
        frame=row['session'],row['frame'],row['sim_us']
        if frame in worker or row['mode']!=mode:
            raise ValueError('The worker trace must describe exactly one native arm')
        worker[frame]=row
    for row in trace:
        reply=row['reply']; frame=reply['session'],reply['frame'],reply['sim_us']
        item=worker.pop(frame,None)
        if row['retired_reason'] is None and reply['status'] not in _BINDING_FAILURES:
            if item is None or item['source_sha256']!=reply['source_sha256']:
                raise ValueError('The accepted response must have an emitting same-frame receipt')
            requested=item['status'],tuple(item['control'])
            accepted=reply['status'],tuple(reply['control'])
            if requested!=accepted:
                fallback=item.get('lease')
                if fallback is None or (fallback['status'],tuple(fallback['control']))!=accepted:
                    raise ValueError('The driver did not apply either same-frame choice')
                item['receiver_used_fallback']=True
        row['worker']=item


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('branch',choices=OCCLUSION_BRANCHES)
    parser.add_argument('mode',choices=_MODES)
    parser.add_argument('--lag',type=float,default=0.)
    parser.add_argument('--exit-shift-ticks',type=int,default=0,
                        help='evaluator-only crossing-time shift, at most ±10 physical ticks')
    for key in ('launcher','manifest','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args(argv)
    launcher,manifest=(p.resolve(strict=True) for p in (args.launcher,args.manifest))
    out=args.output.resolve(); log=out.with_name(out.stem+'-worker.log')
    if out.exists() or log.exists():
        parser.error('Choose unused paths in one experiment directory')
    value=run(args.branch,args.mode,args.lag,launcher,manifest,log,exit_shift_ticks=args.exit_shift_ticks)
    content=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with out.open('xb') as stream:
        stream.write(content)
    print(json.dumps({'scenario':args.branch,'mode':args.mode,'trace_sha256':sha256(content).hexdigest(),
                     'metrics':value['metrics']},sort_keys=True),flush=True)


if __name__=='__main__':
    main()
