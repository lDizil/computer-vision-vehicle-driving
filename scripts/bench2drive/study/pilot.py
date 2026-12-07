"""Local bench: real pinned model processes on rendered toy scenarios, not CARLA."""

import argparse
import csv
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
from time import monotonic

from carla_frame_supervisor import FrameSupervisor
from carla_wire import ControlReply, resolve_reply
from lockstep_shadow import bind_trace
from reactive_occlusion_world import OCCLUSION_BRANCHES, OcclusionWireWorld
from reactive_wire_world import OBSERVATION_STRIDE_TICKS, REAR_AXLE_IN_ACTOR_UE_M, _describe


CASE_SHIFT = {'clear-exit':0,'occluded-hold':0,'occluded-exit':10}
FAST_SCREEN = (('clear-exit',0),('occluded-hold',0),*(('occluded-exit',tick) for tick in (-10,-5,0,5,10)))
PAIRS = ('DA','BA','CA','DC','DB')
SESSION = 'mv-locked-study-fixture-v1'
BINDING_FAILURES = ('deadline_expired','stale_frame','invalid_timing')
AUDIT_FRAME = 100


def _json(path, content):
    with path.open('x',encoding='utf-8') as file:
        json.dump(content,file,indent=2,sort_keys=True,allow_nan=False)
        file.write('\n')


def _run(scene,mode,launcher,manifest,log,*,audit=False,exit_shift=None,capture_bank=False):
    shift = CASE_SHIFT[scene] if exit_shift is None else exit_shift
    reply_budget, slow_budget, slow_wait = (25.,4.,3.8) if audit else (6.,4.,3.8)
    argv=[str(launcher),'--worker','--manifest',str(manifest),'--session',SESSION,
          '--rear-axle-in-actor-ue-m',*map(str,REAR_AXLE_IN_ACTOR_UE_M),'--pinhole-verified',
          '--reply-budget-s',str(reply_budget),'--slow-budget-s',str(slow_budget),'--study-mode',mode,
          '--same-frame-wait-s',str(slow_wait),'--paused-simulator','--trace-frames']
    if audit:
        argv.extend(('--study-audit-frame',str(audit)))
    if capture_bank:
        argv.append('--study-capture-bank')
    world=OcclusionWireWorld(scene,session=SESSION,approach='long')
    # Identical pre-decision history for every mode. A near-occluded late exit
    # is intentionally a development stress case, not an independent trial.
    world._ego.x_m=-2.5
    world._ego.speed_mps=5.
    world._approach=replace(world._approach,exit_tick=world._approach.exit_tick+OBSERVATION_STRIDE_TICKS+shift,
                            deadline_ticks=world._approach.deadline_ticks+OBSERVATION_STRIDE_TICKS)
    packet = world.observe()
    trace = []
    with log.open('xb') as diag:
        with FrameSupervisor(argv,cwd=str(manifest.parent),stderr_file=diag) as supervisor:
            reply = supervisor.exchange(packet,deadline_s=monotonic()+60.)
            if (reply.status != 'no_decision' or supervisor.retired_reason is not None):
                raise RuntimeError('Model has not acknowledged the causal warm-up; inspect worker.log')
            world.apply_reply(packet,ControlReply(packet.stamp,packet.sha256,'candidate',(0.,0.,0.)))
            packet = world.observe()
            while world.termination is None:
                before = monotonic()
                deadline = before + reply_budget + .30
                raw = supervisor.exchange(packet,deadline_s=deadline)
                received = monotonic()
                reply = resolve_reply(packet.stamp,packet.sha256,raw,received_s=received,deadline_s=deadline)
                row={'observation':_describe(packet),'reply':{'source_sha256':reply.source_sha256,
                         'session':reply.stamp.session,'frame':reply.stamp.frame,'sim_us':reply.stamp.sim_us,
                         'status':reply.status,'control':reply.control},'exchange_wall_s':received-before,
                     'retired_reason':supervisor.retired_reason,'applied_ticks':0,'next_observation':None}
                if capture_bank:
                    row['fork_initial_state'] = {'frame_id':world.ticks,'pose_xyz_rpy_ue':world._ego.pose,
                        'motion_ue':world._ego.motion,'pedestrian_x_m':world._person_x,'pedestrian_y_m':world._person_y,
                        'pedestrian_exits':world._is_exit,'exit_tick':world._approach.exit_tick,
                        'van_lo':world._van.lo,'van_hi':world._van.hi,'contact_before':world._contact_us is not None}
                trace.append(row)
                if supervisor.retired_reason is not None or reply.status in BINDING_FAILURES:
                    break
                row['applied_ticks'] = world.apply_reply(packet,reply)
                packet = world.observe()
                row['next_observation'] = _describe(packet)
                if audit and row['observation']['frame']==audit:
                    break

    bind_trace(trace,log,'timed')
    stats = world.metrics()
    frames = [r['worker'] for r in trace if r['worker'] is not None]
    counts = {'candidate_frames':sum(r['status']=='candidate' for r in frames),
              'protective_frames':sum(r['status']!='candidate' for r in frames),
              'geometry_changes':sum(r['worker_status']=='geometry_changed' and r['selected_id']!=r.get('fast_choice_id') for r in frames),
              'slow_launches':sum(r.get('trigger')=='launched' for r in frames),
              'slow_usable_worker_changes':sum(r.get('slow_disposition')=='applied' and not r.get('receiver_used_fallback')
                                               and r.get('selected_id')!=r.get('fast_choice_id') for r in frames),
              'slow_wait_expired':sum(r['worker_status']=='slow_wait_expired' for r in frames),
              'slow_busy':sum(r.get('trigger')=='busy' for r in frames),
              'slow_veto_refusals':sum(r.get('slow_proposed_id') is not None and r.get('safety_veto')!= 'applied'
                                       and r.get('safety_veto') is not None for r in frames),
              'transport_errors':sum(r['retired_reason'] is not None or r['reply']['status'] in BINDING_FAILURES for r in trace)}
    return {'scope':'local_lockstep_real_cpu_models_synthetic_rasters', 'scene':scene,'mode':mode,'seed':0,'exit_shift_ticks':shift,
            'render_hz_physics':20,'input_stride':10,'slow_budget_s':slow_budget,'same_frame_wait_s':slow_wait,
            'manifest_sha256':sha256(manifest.read_bytes()).hexdigest(),'metrics':stats,'counts':counts,
            'input_audit_only':bool(audit),'input_audit_frame':audit or None,'trace':trace}


def _paired(first, second):
    for i,(before, after) in enumerate(zip(first['trace'], second['trace'])):
        x,y = before['worker'],after['worker']
        if x is None or y is None:
            return {'prefix_verified':False,'fault_index':i}
        fingerprints = ('source_sha256','fast_candidates_sha256','fast_choice_id')
        if any(x.get(k)!=y.get(k) for k in fingerprints):
            return {'prefix_verified':False,'fault_index':i}
        if before['reply']['control']!=after['reply']['control']:
            next_a,next_b = before['next_observation'],after['next_observation']
            return {'prefix_verified':True,'first_change_frame':before['reply']['frame'],
                    'from':x['selected_id'],'to':y['selected_id'],'command_from':before['reply']['control'],
                    'command_to':after['reply']['control'],'next_observation_differs':next_a!=next_b}
    return {'prefix_verified':len(first['trace'])==len(second['trace']), 'first_change_frame':None}



def _timing_diagnostics(row):
    from math import ceil

    frames=[frame['worker'] for frame in row['trace'] if frame['worker'] is not None]
    times = sorted(1000.*(f['slow_finished_s']-f['slow_start_s']) for f in frames if 'slow_finished_s' in f)
    launches=sum(f.get('trigger')=='launched' for f in frames)
    return {'scope':'sampled_lockstep_not_the_realtime_test','slow_launches':launches,
            'delivered_frames':len(row['trace']), 'returned_inside_wait':len(times),
            'p50_ms':times[ceil(.5*len(times))-1] if times else None,
            'p95_ms':times[ceil(.95*len(times))-1] if times else None,
            'p99_ms':times[ceil(.99*len(times))-1] if times else None,
            'completed_inside_300ms_as_logged':sum(x<=300. for x in times)}



def _input_panel(args):
    frozen=[(scene, frame) for scene in CASE_SHIFT for frame in (20,50,100)]
    config={'scope':'real_model_input_ablation_synthetic_rasters','selected':frozen,'seed':0,
            'model_manifest_sha256':sha256(args.manifest.read_bytes()).hexdigest(),
            'spatial_ablation_note':'side camera direct tokens only; Fast bank and peer can still carry correlated data',
            'fast_boxes_ablation_note':'direct Fast actor priors only; Fast trajectory/road are unchanged'}
    _json(args.output/'protocol.json',config)
    results=[]
    for scene,frame in frozen:
        key=f'{scene}-{frame}'
        trace=_run(scene,'A',args.launcher,args.manifest,args.output/(key+'-worker.log'),audit=frame,capture_bank=True)
        _json(args.output/(key+'-trace.json'),trace)
        target=next((x['worker'] for x in trace['trace'] if x['observation']['frame']==frame and x.get('worker')),None)
        result={'scene':scene,'frame':frame,'source_sha256':target.get('source_sha256') if target else None,
                'fast_candidates_sha256':target.get('fast_candidates_sha256') if target else None,
                'arms':target.get('input_ablation') if target else None}
        results.append(result)
        print(json.dumps({**result,'arms':None if result['arms'] is None else
                          {k:v['selected_id'] for k,v in result['arms'].items()}},sort_keys=True),flush=True)
    _json(args.output/'input-ablation.json',results)
    rows=[{'scene':r['scene'],'frame':r['frame'],'full':r['arms']['full']['selected_id'] if r['arms'] else None,
           **{k:r['arms'][k]['selected_id'] if r['arms'] else None for k in ('no_direct_side_rgb','no_fast_boxes','no_independent')}}
          for r in results]
    with (args.output/'input-ablation.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('launcher','manifest','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--scenes',nargs='+',choices=OCCLUSION_BRANCHES,default=list(CASE_SHIFT))
    parser.add_argument('--modes',nargs='+',choices=tuple('ABCD'),default=list('ABCD'))
    parser.add_argument('--input-audit',action='store_true')
    parser.add_argument('--fast-screen',action='store_true',help='seal a fixed Fast-only rendered suite with full candidate receipts')
    parser.add_argument('--ablation-panel',action='store_true',help='run the separately sealed nine same-bank input audits only')
    args=parser.parse_args(argv)
    args.output.mkdir()
    if args.ablation_panel:
        _input_panel(args)
        return
    scenarios = FAST_SCREEN if args.fast_screen else tuple((k,CASE_SHIFT[k]) for k in args.scenes)
    modes = ['A'] if args.fast_screen else args.modes
    protocol={'modes':modes,'scenes':[{'scene':s,'exit_shift_ticks':n} for s,n in scenarios],'fixture_only':True,
              'fast_screen':args.fast_screen,
              'input_audit_frame':AUDIT_FRAME if args.input_audit else None,'physical_dt_s':.05,
              'sample_and_hold_ticks':10,'model_manifest_sha256':sha256(args.manifest.read_bytes()).hexdigest(),
              'equipment':platform.platform()}
    _json(args.output/'protocol.json',protocol)
    rows = {}
    for (scene,shift),mode in product(scenarios,modes):
        key = f'{scene}@{shift:+03}' if args.fast_screen else scene
        stem=f'{key}-{mode}'
        row=_run(scene,mode,args.launcher,args.manifest,args.output/(stem+'-worker.log'),
                 exit_shift=shift,capture_bank=args.fast_screen)
        row['timing_diagnostic'] = _timing_diagnostics(row)
        _json(args.output/(stem+'-trace.json'),row)
        rows[key,mode]=row
        print(scene,mode,row['counts'],row['metrics'],flush=True)
    summary={'runs':[{k:v for k,v in row.items() if k!='trace'} for row in rows.values()],
             'paired':[{'scene':s,'comparison':pair,**_paired(rows[s,pair[1]],rows[s,pair[0]])}
                       for s,pair in product(dict.fromkeys(k for k,_ in rows),PAIRS) if (s,pair[0]) in rows and (s,pair[1]) in rows]}
    _json(args.output/'summary.json',summary)
    with (args.output/'runs.csv').open('x',encoding='utf-8',newline='') as stream:
        records = [dict(scene=r['scene'],mode=r['mode'],**r['metrics'],**r['counts']) for r in rows.values()]
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if args.input_audit:
        scene='occluded-exit'
        row=_run(scene,'A',args.launcher,args.manifest,args.output/'inputs-worker.log',audit=AUDIT_FRAME)
        _json(args.output/'inputs-trace.json',row)
        audit = next((frame['worker']['input_ablation'] for frame in row['trace']
                      if frame['worker'] is not None and 'input_ablation' in frame['worker']),None)
        _json(args.output/'inputs-ablation.json',{'scene':scene,'frame':AUDIT_FRAME,'arms':audit})


if __name__=='__main__':
    main()
