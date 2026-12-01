"""Seal source-only Early Slow results, then compare all arms on the same recorded Fast plans."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import fcntl
import json
from math import isfinite
import os
import tempfile
from time import monotonic

from hybrid_drive.assets.files import check_components
from hybrid_drive.experiments.bounded_io import canonical_json, decode_json, read_bounded, require_hex


INPUT_LEDGER = "c9f392824cb283640b06b67f3641b9ff49ba22f53e0d701f6ba34d56bd2fb859"
EARLY_SCHEDULE = "3ee7df8c5af7187819611749b90eb3368eb34d0cd3bcd5ad7a9497d011ac03a7"
EXPECTED_BRIDGE = "d909060f1162cac4629563169e1241c9424114fbe9292120d0f36c344d013b29"
BASE_ARMS = ("fast","original_slow","dual_slow_unchecked","timed_hybrid")
ARMS = BASE_ARMS + ("early_guarded",)
EXPECTED_COUNTS = {"2021.05.25.14.26.37_veh-27_04122_04279":33,
                   "2021.06.28.21.47.53_veh-35_00280_00424":33}
KEYS = ("early_history","early_request",*("intermediate",)*6,"anchor_history","anchor_check")
FRAME_BUDGET_S = .5
MINIMUM_LEAD_S = .5
AGE_S = 6.
THREADS = 4
REPO = Path(__file__).resolve().parents[1]
SCHEMA = "mv-fresh66-decisions-v1"
EARLY_SCHEMA = "mv-fresh66-earliest-decisions-v1"
PROTOCOL_SCHEMA = "mv-fresh66-input-inference-protocol-v1"


def digest(data):
    return sha256(data).hexdigest()


def read(path,maximum,pin=None):
    if pin is not None:
        require_hex(pin,64,'pinned artifact')
    data=read_bounded(path,maximum)
    if pin is not None and digest(data)!=pin:
        raise ValueError(f'Artifact changed after freeze: {path.name}')
    return decode_json(data),digest(data)


def seal(path,record):
    """No competing process may replace a checkpoint or an authoritative final file."""
    blob=canonical_json(record)+b'\n'
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            os.link(temp,path,follow_symlinks=False)
        finally:
            temp.unlink(missing_ok=True)
    return digest(blob)


def make_protocol(scoring_pin,factory_files):
    require_hex(scoring_pin,64,'evaluator protocol')
    package=REPO/'src/hybrid_drive'
    code={}
    for path in sorted(package.rglob('*.py')):
        if path.is_file():
            check_components(path)
            body=read_bounded(path,512*1024) if path.stat().st_size else b''
            code[path.relative_to(REPO).as_posix()]=digest(body)
    code['scripts/run_fresh66_blind.py']=digest(read_bounded(Path(__file__),512*1024))
    if len(factory_files)!=len({p.name for p in factory_files}) or not factory_files:
        raise ValueError('Provide the trusted native adapter sources with unique names')
    return {'schema':PROTOCOL_SCHEMA,'input_ledger_sha256':INPUT_LEDGER,'early_schedule_sha256':EARLY_SCHEDULE,
            'evaluation_protocol_sha256':scoring_pin,'code':code,
            'external_adapter_files':{p.name:digest(read_bounded(p,512*1024)) for p in factory_files},
            'arms':list(ARMS),'baseline_window_counts':EXPECTED_COUNTS,'bridge_sha256':EXPECTED_BRIDGE,
            'depth_arm':'experimental v10 acquisition not timed on these inputs; off',
            'runtime':{'torch_intraop_threads':THREADS,'cv2_threads':1,
                       'fast_wh':[384,216],'independent_wh':[1600,900],
                       'early_worker':'same process native receipt, isolated compute timing from predecoded frames',
                       'anchor_review':'fixed causal 1x capture schedule; optimistic excludes contention and RGB decode',
                       'early_frame_budget_s':FRAME_BUDGET_S,'minimum_lead_s':MINIMUM_LEAD_S,'max_wall_age_s':AGE_S,
                       'early_fallback':'unchanged fast arm, even if early history missing'},
            'scope':'recorded sampled paired choices; not CARLA or a measured end-to-end live rate'}


def validate_index(index):
    if index['schema']!='mv-openscene-test-mv66-observed-v1' or index['clock_kind']!='source_association':
        raise ValueError('Wrong sealed observation schema')
    source=index['source']
    if (source['causal_input_ledger_sha256'],source['causal_schedule_sha256'])!=(INPUT_LEDGER,EARLY_SCHEDULE):
        raise ValueError('Index not bound to the exact neutral and early schedules')
    anchors=index['anchors']
    frames=index['frames']
    sequences=index['sequences']
    names=[a['sample_token'] for a in anchors]
    miss=0
    mentioned=set()
    if Counter(a['recording'] for a in anchors)!=EXPECTED_COUNTS or len(set(names))!=66 or set(names)!=sequences.keys():
        raise ValueError('Wrong predeclared population')
    for a in anchors:
        sample,history,recording=a['sample_token'],a['history_tokens'],a['recording']
        if len(history)!=1:
            raise ValueError('The primary comparison consumes exactly one earlier capture')
        seq=sequences[sample]
        slots=seq['timeline']
        if tuple(s['phase'] for s in slots)!=KEYS or (slots[-2]['sample_token'],slots[-1]['sample_token'])!=(history[0],sample):
            raise ValueError('Early and primary comparison must reference the same anchor')
        tokens=[]; clocks=[]
        for slot in slots:
            if slot['status']=='missing':
                if slot['phase'] in KEYS[-2:]:
                    raise ValueError('Cannot drop a primary observation')
                continue
            token=slot['sample_token']
            f=frames[token]
            if slot['status']!='available' or (slot['time_us'],recording)!=(f['ref_time_us'],f['recording']):
                raise ValueError('Frames do not match causal schedule')
            tokens.append(token)
            clocks.append(slot['time_us'])
            mentioned.add(token)
        if len(set(tokens))!=len(tokens) or any(b<=a for a,b in zip(clocks,clocks[1:])):
            raise ValueError('A sequence cannot repeat or swap observations')
        complete=len(clocks)==10
        if seq['complete_timeline'] is not complete:
            raise ValueError('Incorrect sequence coverage')
        if not complete:
            miss+=1
    if miss!=1 or mentioned!=frames.keys() or len(mentioned)!=561:
        raise ValueError('The union and one deliberately incomplete sequence are fixed')


def model_for(factory_files):
    import cv2
    import torch

    from hybrid_drive.adapters.sparse4d_boxes import CanonicalSparse4DObserver
    from hybrid_drive.experiments.curved_fast import CurvedFast
    from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid
    import native_cycle
    import metric_observer

    files={p.resolve() for p in factory_files}
    if not {Path(native_cycle.__file__).resolve(),Path(metric_observer.__file__).resolve()}<=files:
        raise ValueError('Imported source did not match the pre-frozen native adapter')
    base,bridge,profile=native_cycle.load_native_cycle()
    if bridge!=EXPECTED_BRIDGE:
        raise ValueError('Unexpected learned Bridge weights')
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(1)
    model=ObjectTimeHybrid(base.encoder,CurvedFast(base.fast),base.risk,base.language,CanonicalSparse4DObserver(base.observer))
    return model,bridge,{'native':profile,'torch':torch.__version__,'cv2':cv2.__version__}


def compute_early(model,request_slots,load):
    from hybrid_drive.experiments.forward_risk import ForwardRiskEstimator
    from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope

    if tuple(slot['phase'] for slot in request_slots)!=KEYS[:2]:
        raise ValueError('The early caller can supply exactly two causal slots')
    if any(slot['status']!='available' for slot in request_slots):
        return {'status':'missing_early_history'}
    # Neither a later pose nor later availability is a request feature.
    before,request=(slot['sample_token'] for slot in request_slots)
    low0,low1=load(before),load(request)
    high0,high1=load(before,True),load(request,True)
    at=monotonic()
    try:
        prepared=model.prepare_fast(low0,low1)
    except OutOfPlanningEnvelope:
        return {'status':'early_out_of_envelope','source':request}
    response=ForwardRiskEstimator(model).inspect(prepared,high0,high1)
    return {'status':response.disposition,'source':request,
            'source_plan_sha256':prepared.plan.candidates_hash,'source_t_s':prepared.plan.t_ref_s,
            'source_capture_sha256':low1.content_sha256,'source_high_sha256':high1.content_sha256,
            'receipt_s':monotonic()-at,'event':asdict(response.event) if response.event else None}


def early_budget_status(capture_s, receipt_s, fast_s, risk_start_s):
    times=(capture_s,receipt_s,fast_s,risk_start_s)
    if any(type(x) not in (int,float) or not isfinite(x) or x<0 for x in times):
        raise ValueError('Invalid independent wall-clock duration')
    if receipt_s>capture_s:
        return 'reply_after_anchor_ingress'
    completion=capture_s+fast_s
    if fast_s>=FRAME_BUDGET_S:
        return 'fast_exhausted_frame_budget'
    if completion>=AGE_S:
        return 'expired_wall_age'
    if risk_start_s-completion<MINIMUM_LEAD_S:
        return 'outside_reaction_lead'
    return None


def review_early(sealed,ready,sequence,load,fast_s):
    from hybrid_drive.experiments.camera_reobservation import VisualSeed
    from hybrid_drive.experiments.forward_advisory import ForecastEvent, PublishedForecast, WorldTrack, review_forecast

    def passed(reason,record=None):
        value={'status':'passthrough','reason':reason}
        return value if record is None else value|{'trace':record}

    if sealed['status']!='issued':
        return passed(sealed['status']),None
    if not sequence['complete_timeline']:
        return passed('incomplete_history_at_anchor'),None
    source_slot=sequence['timeline'][1]
    if source_slot['sample_token']!=sealed['source']:
        raise ValueError('Early result belongs to another window')
    raw=sealed['event'].copy()
    raw['source_region']=VisualSeed(**raw['source_region'])
    raw['track']=WorldTrack(**raw['track'])
    event=ForecastEvent(**raw)
    receipt=sealed['receipt_s']
    capture_s=(ready.current.ref_time_us-source_slot['time_us'])/1e6
    why=early_budget_status(capture_s,receipt,fast_s,event.risk_start_s-event.source_t_s)
    if why:
        return passed(why),None
    began=monotonic()
    # Timing is measured even on frames whose source request abstains. The
    # diagnostic excludes rectification as the runtime predecodes each frame.
    history=tuple(load(x['sample_token']) for x in sequence['timeline'][1:-2])+(ready.previous,ready.current)
    if (event.source_t_s!=source_slot['time_us']/1e6
        or (history[0].content_sha256,event.source_plan_sha256,event.source_t_s,event.independent_capture_sha256)!=(
           sealed['source_capture_sha256'],sealed['source_plan_sha256'],sealed['source_t_s'],sealed['source_high_sha256']
    ) or event.source_capture_sha256!=history[0].content_sha256):
        raise ValueError('Early risk lost its exact source binding')
    base_clock=capture_s+fast_s
    review_started=monotonic()
    result=review_forecast(ready,PublishedForecast(event,sequence['recording'],0.,receipt),
                           epoch_id=sequence['recording'],max_wall_age_s=AGE_S,minimum_lead_s=MINIMUM_LEAD_S,
                           camera_history=history,clock=lambda:base_clock+monotonic()-review_started)
    check_s=monotonic()-review_started
    spent=fast_s+check_s
    why=early_budget_status(capture_s,receipt,spent,event.risk_start_s-event.source_t_s)
    trace={'verdict':result.disposition,'actual_anchor_s':capture_s,'receipt_s':receipt,
           'fast_compute_s':fast_s,'review_compute_s':check_s,'decoded_history_s':max(0.,review_started-began),
           'remaining_wall_lead_s':event.risk_start_s-event.source_t_s-capture_s-spent,
           'camera':asdict(result.camera) if result.camera else None}
    if why or not result.arbitration.slow.used:
        return passed(why or result.disposition,trace),None
    chosen=result.arbitration.selection.candidate_id
    if chosen is None:
        raise ValueError('A positive Early decision must choose an actual current Fast trajectory')
    return {'status':'applied','trace':trace},chosen


def compute_comparison(model,anchor,sequence,early,load):
    from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope

    before,=anchor['history_tokens']
    token=anchor['sample_token']
    previous,current=load(before),load(token)
    row={'sample_token':token,'recording':anchor['recording'],'ref_time_us':current.ref_time_us,
         'snapshot_sha256':current.content_sha256,'history_sha256':previous.content_sha256}
    t=monotonic()
    try:
        ready=model.prepare_fast(previous,current)
    except OutOfPlanningEnvelope:
        return row|{'status':'out_of_envelope','candidates':[],
                    'arms':{arm:{'status':'out_of_envelope','selected_id':None} for arm in ARMS},
                    'early':{'status':'passthrough','reason':'out_of_envelope'}}
    fast_s=monotonic()-t
    diagnostic,chosen=review_early(early,ready,sequence|{'recording':anchor['recording']},load,fast_s)
    r=model.compare_prepared(ready,lambda:(load(before,True),load(token,True)))
    arms=r.decisions['arms'].copy()
    if set(arms)!=set(BASE_ARMS):
        raise ValueError('Unexpected paired-baseline definitions')
    arms['early_guarded']=arms['fast'].copy() if chosen is None else {'status':'candidate','selected_id':chosen}
    p=r.plan
    view=r.scene.road
    return row|{'status':'ok','plan_hash':p.candidates_hash,'count':len(p.candidates),
                'plan_id':p.plan_id,'plan_ref_pose':[p.reference_pose.x,p.reference_pose.y,p.reference_pose.heading],
                'plan_ref_time_s':p.t_ref_s,'slow_sources':r.slow_sources,'arms':arms,
                'counterfactual':r.decisions['counterfactual'],'joint_order':r.decisions['joint_order'],
                'audited_order':r.decisions['audited_order'],'early':diagnostic,'fast_wall_s':fast_s,
                'forecast':{'scene_sha256':r.scene.content_sha256,'road_sha256':view.content_sha256,
                            'actors':len(r.scene.boxes),'road_known':int(view.known.sum())},
                'candidates':[{'candidate_id':c.candidate_id,'poses':c.trajectory.poses.tolist(),
                               'dt_s':c.trajectory.interval_s} for c in p.candidates]}


def execute(args):
    from hybrid_drive.experiments.box_motion_inputs import load_motion_snapshot

    root=Path(args.work)
    observed=Path(args.observed)
    protocol,protocol_sha=read(root/'inference-protocol.json',256*1024,args.protocol_sha)
    if protocol!=make_protocol(args.scoring_protocol_sha,args.factory_file):
        raise ValueError('Code or decoder profile changed since the inference freeze')
    index,index_sha=read(observed/'index.json',16*1024**2,args.input_index_sha)
    validate_index(index)
    try:
        (root/'labels/sentinel').read_bytes()
    except PermissionError:
        pass
    else:
        raise ValueError('Inference cannot access evaluator-only artifacts')
    model,bridge,profile=model_for(args.factory_file)
    begin=monotonic()
    current=args.stage=='current'
    stage_key='current' if current else 'early'
    final=root/('blind-decisions.json' if current else 'early-messages.json')
    if final.exists():
        raise ValueError('Inference stage was already sealed')
    header={'future_annotations_used':False,'evaluation_protocol_sha256':args.scoring_protocol_sha,
            'input_ledger_sha256':INPUT_LEDGER,'early_schedule_sha256':EARLY_SCHEDULE,'input_index_sha256':index_sha,
            'run_profile':profile,'bridge_sha256':bridge,'inference_protocol_sha256':protocol_sha}
    early_rows={}
    if current:
        early_payload,early_sha=read(root/'early-messages.json',8*1024**2,args.early_sha)
        if early_payload['schema']!=EARLY_SCHEMA or any(early_payload[k]!=v for k,v in header.items()):
            raise ValueError('Early messages changed since the first causal stage')
        early_rows={r['sample_token']:r for r in early_payload['rows']}
        if set(early_rows)!=set(index['sequences']) or len(early_payload['rows'])!=66:
            raise ValueError('Early receipts must include all 66 neutral anchors')
        header|={'early_messages_sha256':early_sha}
    checkpoints=root/(stage_key+'-checkpoints')
    checkpoints.mkdir(exist_ok=True)
    parent_digest=digest(canonical_json(header))
    reports=[]
    for i,anchor in enumerate(index['anchors'],1):
        token=anchor['sample_token']
        require_hex(token,16,'anchor token')
        p=checkpoints/(token+'.json')
        if p.exists():
            if not args.resume:
                raise ValueError('Explicit resume only after the previous run terminated')
            stored,_=read(p,768*1024)
            if stored['parent_sha256']!=parent_digest or stored['decision']['sample_token']!=token:
                raise ValueError('Unverifiable checkpoint structure')
            row=stored['decision']
        else:
            seq=index['sequences'][token]
            permitted={s['sample_token'] for s in seq['timeline'][:2] if s['status']=='available'}

            def load(key,high=False):
                if not current and key not in permitted:
                    raise ValueError('The early stage cannot decode a later capture for this query')
                return load_motion_snapshot(observed,key,index['frames'][key],rectified_wh=(1600,900) if high else (384,216))
            row=(compute_comparison(model,anchor,seq,early_rows[token],load) if current else
                 {'sample_token':token}|compute_early(model,seq['timeline'][:2],load))
            seal(p,{'parent_sha256':parent_digest,'decision':row})
        reports.append(row)
        if i%4==0 or i==len(index['anchors']):
            print(f'{args.stage}: {i}/66 sealed rows',flush=True)
    value=header|{'schema':SCHEMA if current else EARLY_SCHEMA,'rows':reports,'wall_seconds':monotonic()-begin}
    print(json.dumps({'windows':66,'stage':args.stage,'decisions_sha256':seal(final,value)}),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','early','current'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--observed',type=Path)
    p.add_argument('--scoring-protocol-sha',required=True)
    p.add_argument('--factory-file',type=Path,action='append',required=True)
    p.add_argument('--protocol-sha')
    p.add_argument('--input-index-sha')
    p.add_argument('--early-sha')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.stage=='freeze':
        a.work.mkdir(parents=True,exist_ok=True)
        print(seal(a.work/'inference-protocol.json',make_protocol(a.scoring_protocol_sha,a.factory_file)))
        return
    if not a.observed or not a.protocol_sha or not a.input_index_sha or (a.stage=='current' and not a.early_sha):
        p.error('Each inference process needs the exact input and prior stage seals')
    with (a.work/(a.stage+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(a)


if __name__=='__main__':
    main()
