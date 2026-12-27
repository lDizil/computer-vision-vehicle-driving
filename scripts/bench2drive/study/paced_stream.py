"""Independent-tick stamped sensor replay; no simulator/evaluator clock waits on inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
from resource import RUSAGE_CHILDREN,RUSAGE_SELF,getrusage
from time import monotonic_ns,sleep

from carla_frame_supervisor import FrameSupervisor
from carla_wire import FrameStamp,NavFix,RawObservation
from reactive_occlusion_world import OcclusionWireWorld
from reactive_wire_world import REAR_AXLE_IN_ACTOR_UE_M
from study.diagnostics_io import canonical_sha256,file_sha256,write_json


PERIOD_NS=50_000_000
SESSION='mv-local-20hz-stamped-v1'
LAG=10
_STOP=(0.,0.,1.)


def _ns(seconds):
    return round(seconds*1e9)


def _summary(runs,directory):
    from study.diagnostics_timing import timing_comparison

    report=timing_comparison(*[(m,f) for m,f in runs])
    write_json(directory/'timing.json',report)
    return report


def _workload():
    # Render one evaluator-owned pair outside the timed interval. Replay raw
    # arrays and sensor states rather than render on the dispatch clock.
    world=OcclusionWireWorld('occluded-exit',session=SESSION,approach='long')
    world._ego.speed_mps=5.
    world._ego.x_m=2.5
    first=world.observe()
    from carla_wire import ControlReply

    world.apply_reply(first,ControlReply(first.stamp,first.sha256,'candidate',(0.,0.,0.)))
    second=world.observe()
    return (first,second)


def _packet(frame, samples):
    source=samples[(frame//LAG)%len(samples)]
    stamp=FrameStamp(SESSION,frame,frame*(PERIOD_NS//1000))
    nav=NavFix(stamp,source.navigation.pose_xyz_rpy_ue,source.navigation.motion_ue)
    return RawObservation(nav,source.bgra)


def _read_worker(log):
    frames,completions,attestations = {},{},[]
    keys={'MV_FRAME_TRACE':frames,'MV_SLOW_COMPLETION':completions}
    for line in log.read_text(encoding='utf-8',errors='replace').splitlines():
        tag,_,value=line.partition(' ')
        if tag=='MV_LOADED_MODEL':
            attestations.append(json.loads(value))
        elif tag in keys:
            row=json.loads(value)
            key=row['request_id'] if tag=='MV_SLOW_COMPLETION' else row['frame']
            if key in keys[tag]:
                raise ValueError(f'duplicate diagnostic event for {key}')
            keys[tag][key]=row
    return frames,completions,attestations


def _cpu():
    values=[getrusage(tag) for tag in (RUSAGE_SELF,RUSAGE_CHILDREN)]
    return (sum(v.ru_utime+v.ru_stime for v in values),values[1].ru_maxrss)


def _run(mode,launcher,manifest,root,samples,ticks,warmup,stride):
    args=[str(launcher),'--worker','--manifest',str(manifest),'--session',SESSION,
          '--rear-axle-in-actor-ue-m',*map(str,REAR_AXLE_IN_ACTOR_UE_M),'--pinhole-verified',
          '--reply-budget-s','4.','--slow-budget-s','.3','--study-mode',mode,'--trace-frames']
    log=root/f'{mode}-worker.log'
    raw=[]
    busy,waiting,superseded,unsampled=0,0,0,0
    before_cpu,_=_cpu()
    with log.open('xb') as diag:
        with FrameSupervisor(args,stderr_file=diag) as supervisor:
            initial=_packet(0,samples)
            status=supervisor.exchange(initial,deadline_s=(monotonic_ns()/1e9)+60.).status
            if status!='no_decision' or supervisor.retired_reason is not None:
                raise RuntimeError(f'{mode} warm-up failed: {status} / {supervisor.retired_reason}')
            # Schedule every input even when the sole lane is busy. There is
            # no queue of images, and cold start is outside the measurement.
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='mv-pace-link') as lane:
                future=None
                origin=monotonic_ns()+100_000_000

                def exchange(frame):
                    packet=_packet(frame,samples)
                    opened=monotonic_ns()
                    reply=supervisor.exchange(packet,deadline_s=(opened/1e9)+5.)
                    return frame,packet.sha256,opened,monotonic_ns(),reply

                def take(link):
                    f,wire,delivery,received,reply=link.result()
                    record=raw[f-LAG]
                    record.update(delivery_ns=delivery,wire_sha256=wire,wire_status=reply.status,reply_ns=received)
                    return f,received,reply

                for offset in range(ticks):
                    due=origin+offset*PERIOD_NS
                    wait=(due-monotonic_ns())/1e9
                    if wait>0.:
                        sleep(wait)
                    captured=monotonic_ns()
                    frame=offset+LAG
                    row={'frame_id':frame,'sim_time_s':frame*PERIOD_NS/1e9,'capture_ns':captured,'delivery_ns':None,
                         'fast_ready_ns':None,'trigger':'disabled' if mode=='A' else 'unavailable','slow':None,
                         'dispatch':'error','nominal_capture_ns':due,'command':None}
                    raw.append(row)
                    if future is not None and future.done():
                        take(future)
                        superseded+=1
                        future=None
                    if offset % stride:
                        row['dispatch']='not_sampled_by_profile'
                        unsampled+=1
                    elif future is None and supervisor.retired_reason is None and captured<due+PERIOD_NS//2:
                        future=lane.submit(exchange,frame)
                        row['dispatch']='submitted'
                    elif future is not None:
                        row['dispatch']='busy'
                        busy+=1
                    else:
                        row['dispatch']='missed_tick_or_transport_retired'
                        waiting+=1

                    # The output phase is fixed at half a frame, not at
                    # worker completion. A result cannot slide into a newer
                    # sensor generation, even when the host tick was late.
                    commit_due=due+PERIOD_NS//2
                    wait=(commit_due-monotonic_ns())/1e9
                    if wait>0.:
                        sleep(wait)
                    accepted=None
                    if future is not None and future.done():
                        f,received,reply=take(future)
                        if f==frame and received<=commit_due and reply.status=='candidate':
                            accepted=(f,reply)
                        else:
                            superseded+=1
                        future=None
                    applied=monotonic_ns()
                    if accepted is not None and accepted[0]==frame:
                        f,reply=accepted
                        row['command']={'kind':'new_plan','id':f'plan-{f}','applied_ns':applied,'source_frame_id':f,
                                        'control':reply.control}
                    else:
                        row['command']={'kind':'protective','id':f'hold-{frame}','applied_ns':applied,'source_frame_id':None,
                                        'control':_STOP}
                if future is not None:
                    take(future)
                ended_cpu,_peak=_cpu()
    final_cpu,peak=_cpu()
    worker,completions,attestations=_read_worker(log)
    models_verified=(len(attestations)==1 and attestations[0].get('status')=='worker_factory_loaded'
                     and attestations[0].get('launch_manifest_sha256')==file_sha256(manifest)
                     and len(attestations[0].get('verified_model_assets',{}))>=7
                     and len(attestations[0].get('verified_alignment_backbones',{}))==2
                     and bool(attestations[0].get('verified_sparse4d',{}).get('checkpoint_sha256')))
    for row in raw:
        receipt=worker.get(row['frame_id'])
        if receipt is None:
            continue
        if row.get('wire_sha256')!=receipt['source_sha256']:
            raise ValueError('replay dispatch and worker hashes diverged')
        row['worker_status']=receipt.get('worker_status')
        row['raw_trigger_disposition']=receipt.get('trigger')
        ready=receipt.get('fast_ready_s')
        row['fast_ready_ns']=None if ready is None else _ns(ready)
        if mode=='A' or ready is None:
            continue
        trigger=receipt.get('trigger')
        row['trigger']=trigger if trigger in ('launched','busy','visibility_cooldown','overlap_cooldown') else 'not_triggered'
        for field in ('trigger_profile', 'visibility_rise_pp', 'brake_memory_us', 'trigger_reason', 'overlap_repeat_us', 'next_entry_s'):
            row[field] = receipt.get(field)
        row['visibility_repeat_us']=receipt.get('visibility_repeat_us')
        if trigger=='launched':
            request=receipt['slow_request_id']
            done=completions.get(request)
            start=receipt['slow_submitted_s'] if done is None else done.get('start_s',receipt['slow_submitted_s'])
            end=None if done is None else done.get('end_s')
            deadline = receipt['slow_deadline_s']
            source_expired = (row['nominal_capture_ns']+PERIOD_NS//2)/1e9
            status = ('unfinished' if done is None else 'error' if done['status']=='error' else
                      'timeout' if end is None or end>deadline else 'stale' if end>=source_expired else 'rejected')
            row['slow']={'start_ns':_ns(start),'end_ns':None if end is None else _ns(end),'deadline_ns':_ns(deadline),
                         'status':status,'arbiter':'not_evaluated'}
    frames=root/f'{mode}-frames.jsonl'
    with frames.open('x',encoding='utf-8') as stream:
        for row in raw:
            stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    meta={'schema_version':1,'mode':mode,'evidence':'diagnostic','clock':'monotonic_ns','independent_tick':True,
          'wait_for_slow':False,'real_models_verified':models_verified,'profile_id':f'local_mac_fixed_schedule_20hz_stride{stride}',
          'workload_sha256':canonical_sha256([p.sha256 for p in samples]),'first_frame_id':LAG,'input_frames':ticks,
          'warmup_frames':warmup,'input_hz':20,'max_capture_jitter_ms':12.,
          'main_start_ns':origin+warmup*PERIOD_NS,'main_end_ns':origin+ticks*PERIOD_NS,
          'equipment':None,'resources':None,'trace_sha256':file_sha256(frames),
          'parent_cpu_s_before_worker_reap':ended_cpu-before_cpu,
          'cpu_s_episode_including_startup_and_drain':final_cpu-before_cpu,
          'rusage_child_lifetime_peak_not_per_arm':peak,
          'hardware_note':platform.platform(),'dispatch':{'dropped_busy':busy,'missed_or_transport':waiting,'not_sampled_by_profile':unsampled,
          'late_stamped_results_rejected':superseded,'classifier':'one in-flight/latest generation only'},
          'limitations':'Synthetic pre-rendered read-only streams, no CARLA/high-precision physical actuation. Command rows are host publications, not measured vehicle movement. This fixed-cadence stress does not request Slow revisions; no response is granted actuation authority.'}
    write_json(root/f'{mode}-meta.json',meta)
    return meta,raw


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ('launcher','manifest','output'):
        parser.add_argument('--'+option,type=Path,required=True)
    parser.add_argument('--ticks',type=int,default=200)
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--stride',type=int,choices=(1,10),default=1,
                        help='10 preserves model history as a separate sample diagnostic, not real-time throughput')
    args=parser.parse_args(argv)
    if not 0<=args.warmup<args.ticks<=2400:
        parser.error('Choose at most 2400 ticks and a shorter warm-up')
    args.output.mkdir()
    samples=_workload()
    report=_summary([_run(mode,args.launcher,args.manifest,args.output,samples,args.ticks,args.warmup,args.stride)
                     for mode in ('A','D')],args.output)
    print(json.dumps({arm['profile']['mode']:{'coverage':arm['coverage'],'metrics':arm['metrics']} for arm in report['arms']},sort_keys=True))


if __name__=='__main__':
    main()
