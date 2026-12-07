"""Replay a frozen Webots A decision in two separate, evaluator-owned trajectory forks."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import importlib.util
import json
from math import cos, isclose, isfinite, pi, radians, remainder, sin
import os
from pathlib import Path
import re
import shutil
from signal import SIGKILL, SIGTERM
import subprocess
import sys
from time import monotonic, monotonic_ns, sleep


_SCOPE = 'webots_counterfactual_tracking_diagnostic'
_FORK_FRAMES = 50
_DT = .05
_ROLES = ('fast', 'alternative')
_SOURCE_FILES = ('start.json', 'trace.jsonl', 'worker.log', 'referee.jsonl', 'project/worlds/episode.wbt')
_INPUT_CAP = 128 * 1024 * 1024
_SEED = 1_000_000
_POLICY = {'controller': 'straight_tracker_v1', 'position_limit_m': .25, 'lateral_limit_m': .08,
           'yaw_limit_rad': .06, 'max_throttle': .65, 'max_brake': .6, 'max_speed_mps': 9.,
           'mass_acceleration_mps2': 2.8, 'service_deceleration_mps2': 4.5}


def _encoded(item):
    return json.dumps(item, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()


def _hash(item):
    return sha256(_encoded(item)).hexdigest()


def _digest(path):
    with path.open('rb') as stream:
        digest=sha256()
        for data in iter(lambda:stream.read(1<<20),b''):
            digest.update(data)
    return digest.hexdigest()


def _load(path):
    if not path.is_file() or path.stat().st_size > _INPUT_CAP:
        raise ValueError(f'Missing or oversized local artifact: {path.name}')
    return json.loads(path.read_bytes())


def _rows(path, marker=''):
    if not path.is_file() or path.stat().st_size > _INPUT_CAP:
        raise ValueError(f'Missing or oversized local trace: {path.name}')
    with path.open(encoding='utf-8', errors='replace') as stream:
        return [json.loads(line[len(marker):]) for line in stream if line.startswith(marker)]


def _write(path, item):
    with path.open('xb') as stream:
        stream.write(_encoded(item) + b'\n')


def _timed_rows(path):
    rows = _rows(path)
    if not rows or any(type(r.get('frame_id')) is not int or r['frame_id'] != i
                       or not isclose(r['sim_time_s'], i*_DT, rel_tol=0., abs_tol=1e-6)
                       for i,r in enumerate(rows,1)):
        raise ValueError(f'{path.name} does not contain a complete 20 Hz prefix')
    return {r['frame_id']:r for r in rows}


def _sha(value):
    return type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _state(row, world_digest):
    actors = sorted(row['actors'], key=lambda a:a['actor_id'])
    if len({a['actor_id'] for a in actors}) != len(actors):
        raise ValueError('Duplicate referee actor')
    fields = ('position_enu_m','rotation_enu','velocity_enu')
    state = [row['ego'][k] for k in fields]
    state.extend([a['actor_id'],*[a[k] for k in fields]] for a in actors)
    return _hash([row['frame_id'],{'world_sha256':world_digest,'script_phase_frame':row['frame_id']},state])


def _actor_state(row):
    keys=('actor_id','position_enu_m','rotation_enu','velocity_enu','type')
    return tuple(tuple(actor[k] for k in keys) for actor in sorted(row['actors'],key=lambda actor:actor['actor_id']))


def _actuation_ok(row, following):
    requested, actual = row.get('actuator'), row.get('actuator_readback')
    if row.get('command_applied') is not True or not isinstance(requested,dict) or not isinstance(actual,dict):
        return False
    keys = {'steer_rad','throttle','brake','gear'}
    next_sensor = row.get('next_sensor') or {}
    return (set(requested) == set(actual) == keys and requested['gear'] == actual['gear'] == 1
            and all(type(d[k]) in (int,float) and isfinite(d[k]) for d in (requested,actual) for k in keys)
            and all(isclose(requested[k],actual[k],abs_tol=1e-8,rel_tol=0.) for k in ('gear','throttle','brake'))
            and 0 <= requested['throttle'] <= 1 and 0 <= requested['brake'] <= 1 and abs(requested['steer_rad']) <= .55
            and not (requested['throttle'] and requested['brake'])
            and next_sensor.get('frame_id') == following['frame_id'] == row['frame_id']+1
            and next_sensor.get('camera_sha256') == following['camera_sha256'])


def _bank(path, row):
    record, = (w for w in _rows(path, 'MV_FRAME_TRACE ') if w.get('frame')==row['frame_id']
               and w.get('source_sha256') == row.get('wire_sha256'))
    bank = record['candidate_poses']
    if not isinstance(bank,list) or not 1 <= len(bank) <= 8:
        raise ValueError('Expected a bounded candidate bank')
    geometry = [[c['candidate_id'], c['interval_s'], c['ego_poses']] for c in bank]
    digest = sha256(json.dumps(geometry,separators=(',', ':'),allow_nan=False).encode()).hexdigest()
    if digest != record['fast_candidates_sha256'] or len({c[0] for c in geometry}) != len(geometry):
        raise ValueError('Candidate bank geometry or identity mismatch')
    return record


def _current_bank(path,row):
    until=monotonic()+.2
    while True:
        try:
            return _bank(path,row)
        except ValueError:
            if monotonic()>=until:
                raise
            sleep(.005)


def _candidate(bank, candidate_id):
    if candidate_id not in bank['fast_eligible_ids']:
        raise ValueError(f'{candidate_id}: not kinematically eligible in the unchanged Fast bank')
    item, = (c for c in bank['candidate_poses'] if c['candidate_id'] == candidate_id)
    poses = item['ego_poses']
    if (item['interval_s'] != .5 or len(poses) != 5 or any(len(p)!=3 for p in poses)
            or any(type(x) not in (int,float) or not isfinite(x) for p in poses for x in p)
            or any(not 0 <= p[0] <= 24. or abs(p[1])>1e-8 or abs(p[2])>1e-8 for p in poses)
            or any(a[0]>b[0]+1e-9 for a,b in zip(poses,poses[1:]))):
        raise ValueError(f'{candidate_id}: counterfactual tracker only supports the native straight 2.5 s envelope')
    return item


def _same_state(receipt, actual):
    return (receipt['observation_sha256']==actual['observation_sha256'] and
            receipt['camera_sha256']==actual['camera_sha256'])


def freeze(run, source, frame, alternative, output, offered=None, repo=None):
    if type(frame) is not int or not 11 <= frame <= 189 or type(alternative) is not str:
        raise ValueError('Select one anchored decision frame and its declared alternative')
    run, source = run.resolve(strict=True), source.resolve(strict=True)
    manifest_path = run/'manifest.json'
    study = _load(manifest_path)
    if _load(run/'manifest-integrity.json')['manifest_sha256'] != _digest(manifest_path):
        raise ValueError('Study manifest changed after freeze')
    if study['scope'] != 'webots_local' or study['stand']['model_observation_stride_ticks'] != 10:
        raise ValueError('This replay targets the measured native Webots lockstep route arm only')
    metadata = _load(source/'attempt.json')
    start = _load(source/'start.json')
    keys = ('scenario','route_id','seed','mode','attempt')
    if (any(start[k] != metadata[k] for k in keys) or start['mode']!='A' or
            metadata['status'] not in ('completed','agent_failure') or not 0 <= start['seed'] <= _SEED or
            source != run/'episodes'/start['route_id']/str(start['seed'])/'A'/f"attempt-{start['attempt']:04d}"):
        raise ValueError('Source is not a recorded terminal Fast arm of this frozen study')
    route = next((r for r in study['routes'] if r['route_id']==start['route_id']),None)
    if route is None or route['scenario']!=start['scenario'] or start['seed'] not in study['seeds']:
        raise ValueError('Source is outside the preregistered route inventory')
    pins = {name:_digest(source/name) for name in _SOURCE_FILES}
    if any(metadata['artifacts'].get(name)!=digest for name,digest in pins.items()):
        raise ValueError('Source attempt logs are incomplete or modified')
    world_digest = pins['project/worlds/episode.wbt']
    if start['world_sha256'] != world_digest:
        raise ValueError('Source world differs from the frozen invocation')
    driver = _timed_rows(source/'trace.jsonl')
    referee = _timed_rows(source/'referee.jsonl')
    decision = driver[frame]
    if any(i not in driver or i not in referee for i in range(1,frame+1)) or not _sha(decision.get('wire_sha256')):
        raise ValueError('Decision window lacks original driver/referee/model evidence')
    if not all(_actuation_ok(driver[i],driver[i+1]) for i in range(1,frame)):
        raise ValueError('Original command prefix lacks measured actuator readback')
    if any(referee[i]['contacts'] or referee[i].get('terminal_status') for i in range(1,frame+1)):
        raise ValueError('The selected decision follows or coincides with original termination or contact')
    bank = _bank(source/'worker.log',decision)
    lead = bank['fast_choice_id']
    if lead==alternative or bank['selected_id']!=lead or (decision.get('command') or {}).get('source_frame_id')!=frame:
        raise ValueError('Expected a current Fast choice and a different alternative from the same bank')
    nomination = {'kind':'declared_bank_member','id':alternative}
    if offered is not None:
        offer_start = _load(offered/'start.json')
        offer_meta = _load(offered/'attempt.json')
        if (offer_start['mode'] not in ('C','D') or any(offer_start[k]!=start[k] for k in ('route_id','scenario','seed'))
                or offer_meta['artifacts'].get('start.json')!=_digest(offered/'start.json')
                or offer_start['world_sha256']!=world_digest or any(offer_meta['artifacts'].get(name)!=_digest(offered/name)
                    for name in ('trace.jsonl','worker.log','referee.jsonl','project/worlds/episode.wbt'))):
            raise ValueError('Slow offer must come from a verified same-route/seed/world C or D attempt')
        candidate_row = _timed_rows(offered/'trace.jsonl')[frame]
        candidate_ref = _timed_rows(offered/'referee.jsonl')[frame]
        advice = _bank(offered/'worker.log',candidate_row)
        if (not _same_state(decision,candidate_row) or _state(candidate_ref,world_digest)!=_state(referee[frame],world_digest)
                or advice['fast_candidates_sha256']!=bank['fast_candidates_sha256']
                or advice.get('slow_proposed_id')!=alternative):
            raise ValueError('Slow nomination is not bound to the same observation, state and Fast bank')
        nomination = {'kind':'emitted_slow_nomination','id':alternative,'mode':offer_start['mode'],
                      'worker_log_sha256':_digest(offered/'worker.log')}
    repository = Path(study['bindings']['repo']).resolve(strict=True)
    if repo is not None and Path(repo).resolve() != repository:
        raise ValueError('Do not rebase a fork onto code from another runtime')
    branch_inputs = {'driver_copy':_digest(source/'project/controllers/mv_driver/mv_driver.py'),
                     'referee_copy':_digest(source/'project/controllers/mv_referee/mv_referee.py'),
                     'driver_runtime':_digest(source/'project/controllers/mv_driver/runtime.ini'),
                     'referee_runtime':_digest(source/'project/controllers/mv_referee/runtime.ini')}
    for role in ('driver','referee'):
        key = f'scripts/webots/controllers/mv_{role}/mv_{role}.py'
        if branch_inputs[f'{role}_copy'] != study['bindings']['code_sha256'][key]:
            raise ValueError(f'Source {role} controller differs from the frozen code')
    if not all(_sha(decision.get(key)) for key in ('observation_sha256','wire_sha256')):
        raise ValueError('Invalid source capture hashes')
    plan = {'schema_version':1,'scope':_SCOPE,'source_attempt':str(source),'source_study':str(run),
            'source_study_sha256':_digest(manifest_path),'source_attempt_sha256':_digest(source/'attempt.json'),
            'source_artifacts':pins,'controllers':branch_inputs,'repo':str(repository),
            'seed':start['seed'],'route_id':start['route_id'],'scenario':start['scenario'],'frame_id':frame,
            'window_id':f"{start['route_id']}/seed{start['seed']}/f{frame}",'world_sha256':world_digest,
            'observation_sha256':decision['observation_sha256'],'wire_sha256':decision['wire_sha256'],
            'fast_candidates_sha256':bank['fast_candidates_sha256'],'fast_choice_id':lead,'nomination':nomination,
            'decision_state_sha256':_state(referee[frame],world_digest),'horizon_s':_FORK_FRAMES*_DT,
            'arms':{'fast':_candidate(bank,lead),'alternative':_candidate(bank,alternative)},
            'policy':_POLICY,'code_sha256':_digest(Path(__file__)),
            'provenance':'Webots only; forced reference tracking does not represent an authority in the nominal driver'}
    output.mkdir()
    plan_path=output/'fork-plan.json'
    _write(plan_path,plan)
    _write(output/'fork-plan-integrity.json',{'fork_plan_sha256':_digest(plan_path)})
    return plan


def _interpolate(poses, tick):
    grid = tick/10
    i = min(int(grid),4)
    left = 0. if i==0 else poses[i-1][0]
    right = poses[i][0]
    return left+(grid-i)*(right-left),(right-left)/.5


def _control(poses, tick, progress, speed):
    x,target = _interpolate(poses,tick)
    # Track each stored trajectory interval. No actor, map or future truth
    # enters the controller; measured ego state closes this diagnostic loop.
    error = x-progress
    target = min(_POLICY['max_speed_mps'],max(0.,target+1.6*error))
    effort = 2.*(target-speed)
    return {'gear':1,'steer_rad':0.,
            'throttle':min(_POLICY['max_throttle'],max(0.,effort/_POLICY['mass_acceleration_mps2'])),
            'brake':min(_POLICY['max_brake'],max(0.,-effort/_POLICY['service_deceleration_mps2']))}


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def _branch_driver(directory):
    import inspect

    driver = _module(directory/'nominal.py','_webots_nominal_driver')
    spec = _load(Path(os.environ['MV_WEBOTS_FORK_DRIVER']))
    capture_rows = {row['frame_id']:row for row in spec['driver_prefix']}
    origin = spec['frame_id']
    selected = spec['candidate']
    start = None
    stop = False
    original_set, original_sample = driver._set,driver.DecisionLink.sample

    def sample(self,packet,row):
        if row['frame_id']<=origin:
            return original_sample(self,packet,row)
        return None  # The experimental trajectory is tracked without future model nominations.

    def issue(plant,requested):
        nonlocal start,stop
        caller = inspect.currentframe().f_back
        row = caller.f_locals.get('row')
        if caller.f_code is not driver.run.__code__ or row is None:
            return original_set(plant,requested)
        f = row['frame_id']
        if f<=origin:
            witness = capture_rows.get(f)
            if witness is None or not _same_state(witness,row):
                stop = True
                row['fork_prefix_match'] = False
            else:
                row['fork_prefix_match'] = True
            if f<origin and not stop:
                requested.update(witness['actuator'])
            if f==origin and not stop:
                output = Path(os.environ['MV_WEBOTS_ATTEMPT'])
                # The worker flushes its receipt after its reply; branch only
                # if this actual exchange emitted the promised original bank.
                try:
                    bank = _current_bank(output/'worker.log',row)
                    current = (bank['fast_candidates_sha256']==spec['fast_candidates_sha256'] and
                               bank['fast_choice_id']==spec['fast_choice_id'] and row.get('wire_sha256')==spec['wire_sha256'] and
                               _candidate(bank,selected['candidate_id'])==selected)
                except (OSError,ValueError,TypeError,KeyError):
                    current = False
                if not current:
                    stop = True
                    row['fork_bank_match'] = False
                else:
                    row['fork_bank_match'] = True
                    pos = row['pose_xyz_enu']
                    heading = radians(-row['pose_xyz_rpy_ue'][5])
                    c, s = cos(heading), sin(heading)
                    start = (pos[0],pos[1],c,s)
        if origin<=f<origin+_FORK_FRAMES and start is not None and not stop:
            x,y,c,s = start
            pos = row['pose_xyz_enu']
            progress = (pos[0]-x)*c+(pos[1]-y)*s
            requested.update(_control(selected['ego_poses'],f-origin,progress,row['motion_ue'][0]))
            row['fork_target'] = {'candidate_id':selected['candidate_id'],'source_frame_id':origin,'control_override':True}
        if stop or f>=origin+_FORK_FRAMES:
            requested.update(gear=1,steer_rad=0.,throttle=0.,brake=1.)
        original_set(plant,requested)

    driver._set = issue
    driver.DecisionLink.sample = sample
    driver.run()


def _branch_referee(directory):
    from controller import Supervisor
    referee = _module(directory/'nominal.py','_webots_nominal_referee')
    spec = _load(Path(os.environ['MV_WEBOTS_FORK_REFEREE']))
    target = spec['frame_id']+_FORK_FRAMES
    nominal_record = referee._record
    contacts = []

    def check(frame, goal_x, deadline, corridor, ego, physical_contacts):
        if frame <= spec['frame_id']:
            return referee_terminal(frame,goal_x,deadline,corridor,ego,physical_contacts)
        if physical_contacts:
            contacts.append(frame)
        # Do not stop a branch at first contact; preserve the observed event
        # and the full 51-frame record. Tracking is validated independently.
        if frame==target:
            return 'contact' if contacts else 'fork_horizon'
        return None

    def record(file,row):
        if 'terminal_reason' in row and contacts:
            row.update(first_contact_frame=contacts[0],collision_types=sorted(kinds))
        if 'ego' in row:
            kinds.update(c['type'] for c in row['contacts'])
            row['scenario_state'] = {'world_sha256':spec['world_sha256'],'script_phase_frame':row['frame_id']}
        nominal_record(file,row)

    referee_terminal = referee.terminal
    kinds = set()
    referee.terminal = check
    referee._record = record
    referee.run(Supervisor())


def _preflight(plan):
    run,source = Path(plan['source_study']),Path(plan['source_attempt'])
    study_path = run/'manifest.json'
    if plan['code_sha256']!=_digest(Path(__file__)) or plan['source_study_sha256']!=_digest(study_path):
        raise ValueError('Frozen fork code or study manifest drift')
    if plan['source_attempt_sha256']!=_digest(source/'attempt.json') or any(_digest(source/name)!=pin
              for name,pin in plan['source_artifacts'].items()):
        raise ValueError('Source replay artifacts changed since freeze')
    study = _load(study_path)
    for reference in (*study['files'].values(), *study['bindings']['proto_assets'].values()):
        if reference and _digest(Path(reference['path']))!=reference['sha256']:
            raise ValueError('Runtime executable/model/PROTO differs from frozen source')
    repo = Path(plan['repo'])
    for name,pin in study['bindings']['code_sha256'].items():
        if name.startswith(('src/','scripts/bench2drive/','requirements/')) and _digest(repo/name)!=pin:
            raise ValueError(f'Native model/worker source differs from the source arm: {name}')
    return study,source


def _materialize(plan, source, role, attempt):
    frozen_project = source/'project'
    project = attempt/'project'
    (project/'worlds').mkdir(parents=True)
    world = project/'worlds/episode.wbt'
    shutil.copyfile(frozen_project/'worlds/episode.wbt',world)
    local = Path(__file__).resolve()
    origin = plan['frame_id']
    rows = _timed_rows(source/'trace.jsonl')
    _write(attempt/'fork-driver-input.json',{
        **{k:plan[k] for k in ('frame_id','wire_sha256','fast_candidates_sha256','fast_choice_id')},
        'candidate':plan['arms'][role], 'driver_prefix':[
            {k:rows[i][k] for k in ('frame_id','observation_sha256','camera_sha256','actuator')} for i in range(1,origin+1)]})
    _write(attempt/'fork-referee-input.json',{k:plan[k] for k in ('frame_id','world_sha256')})
    for name,wrapper in (('mv_driver','_branch_driver'),('mv_referee','_branch_referee')):
        old = frozen_project/'controllers'/name
        folder = project/'controllers'/name
        folder.mkdir(parents=True)
        source_name = old/f'{name}.py'
        if _digest(source_name) != plan['controllers'][f'{name.removeprefix("mv_")}_copy']:
            raise ValueError('Frozen controller copy drift')
        shutil.copyfile(source_name,folder/'nominal.py')
        ini = old/'runtime.ini'
        if _digest(ini)!=plan['controllers'][f'{name.removeprefix("mv_")}_runtime']:
            raise ValueError('Frozen controller interpreter config drift')
        shutil.copyfile(ini,folder/'runtime.ini')
        (folder/f'{name}.py').write_text(
            'import importlib.util,sys\nfrom pathlib import Path\n'
            f'spec=importlib.util.spec_from_file_location("_fork_harness",{str(local)!r})\n'
            'module=importlib.util.module_from_spec(spec)\nsys.modules[spec.name]=module\nspec.loader.exec_module(module)\n'
            f'module.{wrapper}(Path(__file__).parent)\n',encoding='utf-8')
    return world


def _terminate(process):
    if process.poll() is not None:
        return process.returncode
    try:
        os.killpg(process.pid,SIGTERM)
        return process.wait(timeout=4)
    except ProcessLookupError:
        return process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,SIGKILL)
        return process.wait(timeout=4)


def _check(plan,source,attempt,role):
    baseline = _timed_rows(source/'trace.jsonl')
    old_ref = _timed_rows(source/'referee.jsonl')
    rows = _timed_rows(attempt/'trace.jsonl')
    ref = _timed_rows(attempt/'referee.jsonl')
    f = plan['frame_id']
    world_digest = plan['world_sha256']
    selection = plan['arms'][role]
    record = {'schema_version':1,'scope':_SCOPE,'role':role,'window_id':plan['window_id'],'source_frame_id':f,
              'candidate_id':selection['candidate_id'],'reference_trajectory':selection,
              'reference_trajectory_sha256':_hash(selection),'status':'unqualified','prefix_verified':False,
              'tracking_verified':False,'covered_s':0.,'contact':None,'min_clearance_m':None}
    if _digest(attempt/'project/worlds/episode.wbt')!=world_digest:
        return {**record,'status':'world_mismatch'}
    for i in range(1,f+1):
        if (i not in rows or i not in ref or not _same_state(baseline[i],rows[i])
                or _state(old_ref[i],world_digest)!=_state(ref[i],world_digest)
                or (i<f and (i+1 not in rows or not _actuation_ok(rows[i],rows[i+1])
                    or baseline[i]['actuator']!=rows[i]['actuator'] or any(not isclose(
                        baseline[i]['actuator_readback'][key], rows[i]['actuator_readback'][key],rel_tol=0.,abs_tol=1e-8)
                        for key in baseline[i]['actuator_readback'])))):
            return {**record,'status':'prefix_mismatch','first_unmatched_frame':i}
    actual = _bank(attempt/'worker.log',rows[f])
    if (actual['fast_candidates_sha256']!=plan['fast_candidates_sha256'] or actual['fast_choice_id']!=plan['fast_choice_id']
            or rows[f].get('wire_sha256')!=plan['wire_sha256'] or _candidate(actual,selection['candidate_id'])!=selection):
        return {**record,'status':'bank_mismatch'}
    source_loads = _rows(source/'worker.log','MV_LOADED_MODEL ')
    replay_loads = _rows(attempt/'worker.log','MV_LOADED_MODEL ')
    load_keys = ('launch_manifest_sha256','status','repository_sources_sha256','verified_model_assets','verified_sparse4d')
    if len(source_loads)!=1 or len(replay_loads)!=1 or any(source_loads[0][key]!=replay_loads[0][key] for key in load_keys):
        return {**record,'status':'native_model_provenance_mismatch'}
    record.update(prefix_verified=True,initial_state_sha256=_state(ref[f],world_digest),fast_candidates_sha256=actual['fast_candidates_sha256'])
    for i in range(f,f+_FORK_FRAMES+1):
        if i in ref and (ref[i].get('scenario'),ref[i].get('seed'),ref[i].get('scenario_state')) != (
                plan['scenario'],plan['seed'],{'world_sha256':world_digest,'script_phase_frame':i}):
            return {**record,'status':'scenario_schedule_mismatch'}
        if i in ref and i in old_ref and _actor_state(ref[i])!=_actor_state(old_ref[i]):
            return {**record,'status':'scripted_actor_state_mismatch','first_unmatched_actor_frame':i}
    covered = 0
    for i in range(f,f+_FORK_FRAMES+1):
        if i not in rows or i not in ref:
            break
        covered = i-f
    contacts = [i for i in range(f,f+covered+1) if ref[i]['contacts']]
    distances = [actor['clearance_m'] for i in range(f,f+covered+1) for actor in ref[i]['actors']]
    record.update(covered_s=covered*_DT,contact=True if contacts else None,first_contact_frame=min(contacts,default=None),
                  min_clearance_m=min(distances,default=None),contact_source='referee_points_not_footprint_overlap')
    if covered!=_FORK_FRAMES:
        return {**record,'status':'horizon_incomplete'}
    start = ref[f]['ego']
    x,y,_ = start['position_enu_m']
    heading=start['yaw_rad']
    c,s = cos(heading),sin(heading)
    sensor_anchor=rows[f]['pose_xyz_enu']
    sensor_heading=-rows[f]['pose_xyz_rpy_ue'][5]*pi/180
    sensor_cos,sensor_sin=cos(sensor_heading),sin(sensor_heading)
    execution=[]
    for tick in range(_FORK_FRAMES):
        i=f+tick
        drow,nxt = rows[i],rows[i+1]
        state=ref[i+1]['ego']
        px,py,_=state['position_enu_m']
        position= (px-x)*c+(py-y)*s
        lateral = -(px-x)*s+(py-y)*c
        target,_=_interpolate(selection['ego_poses'],tick+1)
        heading_error=abs(remainder(state['yaw_rad']-heading,2*pi))
        sx,sy=drow['pose_xyz_enu'][:2]
        sensed_progress = (sx-sensor_anchor[0])*sensor_cos+(sy-sensor_anchor[1])*sensor_sin
        target_actuator=_control(selection['ego_poses'],tick,sensed_progress,drow['motion_ue'][0])
        exercised = ((drow.get('fork_target') or {})=={'candidate_id':selection['candidate_id'],'source_frame_id':f,'control_override':True}
                     and _actuation_ok(drow,nxt) and all(isclose(drow['actuator'][key],value,rel_tol=0.,abs_tol=1e-8)
                                                        for key,value in target_actuator.items()))
        ok = (exercised and abs(position-target)<=_POLICY['position_limit_m'] and abs(lateral)<=_POLICY['lateral_limit_m']
              and heading_error<=_POLICY['yaw_limit_rad'])
        execution.append({'frame_id':i,'source_frame_id':f,'candidate_id':selection['candidate_id'],
                          'kind':'forced_bank_trajectory','tracking_verified':ok,'actuator_verified':exercised,
                          'position_error_m':abs(position-target),'lateral_error_m':abs(lateral),'heading_error_rad':heading_error,
                          'reference_trajectory_sha256':record['reference_trajectory_sha256']})
    verified = bool(distances) and all(row['tracking_verified'] for row in execution)
    return {**record,'fork_execution':execution,'tracking_verified':verified,
            'contact':bool(contacts) if verified else record['contact'],
            'status':('qualified_tracking_diagnostic' if verified else 'no_referee_actor_coverage' if not distances
                      else 'tracking_outside_envelope')}


@contextmanager
def _lock(path):
    with path.open('a+b') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def _headless_env(study, plan):
    runtime=study['bindings'].get('headless_execution')
    if not runtime or study['stand'].get('local_renderer')!='xvfb-mesa-llvmpipe':
        raise ValueError('Linux physical fork requires a sealed Xvfb study')
    if _load(Path('/execution.json'))!=runtime['profile'] or any(_digest(Path(ref['path']))!=ref['sha256'] for ref in runtime['file_pins']):
        raise ValueError('Physical fork runtime drifted from source')
    if (os.environ.get('DISPLAY'),os.environ.get('QT_QPA_PLATFORM'),os.environ.get('LIBGL_ALWAYS_SOFTWARE'))!=(':77','xcb','1'):
        raise ValueError('Only the headless simulator may create a Linux fork')
    expected={'mode':'A','seed':plan['seed'],'paced':False,'worker_manifest_sha256':study['files']['worker_manifest']['sha256']}
    if _load(Path('/bridge/ready.json'))!=expected:
        raise ValueError('Wrong model, mode or seed bound to branch socket')
    cpu=Path(study['stand']['webots_ipc_dir'])
    if cpu != Path('/tmp/mv-wb'):
        raise ValueError('Expected the preregistered short Webots IPC root')
    cpu.mkdir(mode=0o700)
    return {'WEBOTS_TMPDIR':str(cpu),'MV_OCI_MODEL':'1','LIBGL_ALWAYS_SOFTWARE':'1','QT_QPA_PLATFORM':'xcb',
            'LP_NUM_THREADS':'2','USER':'webots','DISPLAY':':77'}


def execute(output,role,limit_s):
    plan_path=output/'fork-plan.json'
    plan=_read_plan(output)
    if (role not in _ROLES or plan['scope']!=_SCOPE or plan['policy']!=_POLICY or plan['horizon_s']!=2.5
            or not 10<=limit_s<=720):
        raise ValueError('Limit one run per arm; valid wall timeout 10–720 seconds')
    study,source=_preflight(plan)
    with _lock(Path(plan['source_study'])/'.run.lock'),_lock(output/'.fork.lock'):
        attempt=output/role
        attempt.mkdir()
        world=_materialize(plan,source,role,attempt)
        start=_load(source/'start.json')
        old = start['controller_env']
        home=attempt/'home'
        for p in (home/'.cache',home/'.config',home/'tmp'):
            p.mkdir(parents=True)
        wanted = {k:v for k,v in old.items() if k.startswith('MV_WEBOTS_')}
        wanted.update(MV_WEBOTS_ATTEMPT=str(attempt),MV_WEBOTS_SAVE_IMAGES='0',
                      MV_WEBOTS_FORK_DRIVER=str(attempt/'fork-driver-input.json'),
                      MV_WEBOTS_FORK_REFEREE=str(attempt/'fork-referee-input.json'))
        # Neither the source ref log nor the private referee metadata is opened
        # by the driver or passed to the sandboxed model process.
        environment = {k:v for k,v in os.environ.items() if k in ('PATH','LANG','LC_ALL','DISPLAY','WAYLAND_DISPLAY')}
        interpreter=Path(study['files']['interpreter']['path'])
        environment.update({**wanted,'HOME':str(home),'CFFIXED_USER_HOME':str(home),'TMPDIR':str(home/'tmp'),
                            'XDG_CACHE_HOME':str(home/'.cache'),'XDG_CONFIG_HOME':str(home/'.config'),
                            'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','PYTHONHASHSEED':str(plan['seed']),
                            'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','VECLIB_MAXIMUM_THREADS':'2',
                            'PATH':str(interpreter.parent)+os.pathsep+environment.get('PATH',os.defpath)})
        if study['stand']['system']=='Linux':
            environment.update(_headless_env(study,plan))
        command = [study['files']['webots']['path'],*study['command_policy']['flags'],str(world)]
        identity = {k:start[k] for k in ('route_id','scenario','seed','mode','attempt')}
        _write(attempt/'start.json',{**identity,'schema_version':1,'scope':_SCOPE,'role':role,'world_sha256':plan['world_sha256'],
                                     'fork_plan_sha256':_digest(plan_path),'command':command,'started_monotonic_ns':monotonic_ns()})
        code=None
        try:
            with (attempt/'webots.log').open('xb') as log:
                process=subprocess.Popen(command,cwd=world.parent.parent,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code=process.wait(timeout=limit_s)
                except subprocess.TimeoutExpired:
                    code=_terminate(process)
                except BaseException:
                    _terminate(process)
                    raise
            result=_check(plan,source,attempt,role)
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            result={'schema_version':1,'scope':_SCOPE,'role':role,'status':'unqualified','window_id':plan['window_id'],
                    'reason':str(exc),'prefix_verified':False,'tracking_verified':False,'covered_s':0.,'contact':None}
        result['exit_code']=code
        _write(attempt/'counterfactual-receipt.json',result)
        pins={name:_digest(attempt/name) for name in (*_SOURCE_FILES,'counterfactual-receipt.json','webots.log','evaluator.json',
                                                       'fork-referee-input.json','fork-driver-input.json','timing-profile.json')
              if (attempt/name).is_file()}
        _write(attempt/'attempt.json',{**identity,'schema_version':1,'scope':_SCOPE,'role':role,'status':result['status'],
                                       'artifacts':pins,'fork_plan_sha256':_digest(plan_path)})
    return result


def pair(output):
    plan_path=output/'fork-plan.json'
    plan=_read_plan(output)
    results={}
    for role in _ROLES:
        attempt=output/role
        metadata_path=attempt/'attempt.json'
        if not metadata_path.is_file():
            results[role]={'scope':_SCOPE,'role':role,'status':'missing','covered_s':0.,'contact':None,
                           'prefix_verified':False,'tracking_verified':False}
            continue
        meta=_load(metadata_path)
        if (meta['scope']!=_SCOPE or meta['role']!=role or meta['fork_plan_sha256']!=_digest(plan_path)
                or any(_digest(attempt/name)!=pin for name,pin in meta['artifacts'].items())):
            raise ValueError(f'Fork branch {role} evidence drift')
        receipt=_load(attempt/'counterfactual-receipt.json')
        if (receipt['window_id']!=plan['window_id'] or receipt.get('role')!=role or receipt.get('scope')!=_SCOPE
                or receipt.get('prefix_verified') and receipt.get('candidate_id')!=plan['arms'][role]['candidate_id']):
            raise ValueError('Branches do not belong to the same decision window')
        results[role]=receipt
    qualified=all(r['prefix_verified'] and r['tracking_verified'] and r['covered_s']==2.5 for r in results.values())
    if qualified:
        qualified=all(r['initial_state_sha256']==plan['decision_state_sha256'] and
                      r['fast_candidates_sha256']==plan['fast_candidates_sha256'] for r in results.values())
        controls={role:_timed_rows(output/role/'referee.jsonl') for role in _ROLES}
        qualified=qualified and all(_actor_state(controls['fast'][i])==_actor_state(controls['alternative'][i])
                                    for i in range(plan['frame_id'],plan['frame_id']+_FORK_FRAMES+1))
    record={'schema_version':1,'scope':_SCOPE,'window_id':plan['window_id'],'source_frame_id':plan['frame_id'],
            'fast_choice_id':plan['fast_choice_id'],'alternative_id':plan['nomination']['id'],
            'preselected_nomination':plan['nomination'], 'eligible_for_requested_window_label':qualified,
            'fork_plan_sha256':_digest(plan_path),'arms':{role:{k:v for k,v in raw.items() if k!='fork_execution'}
                                                       for role,raw in results.items()},
            'limitations':['Webots shell dynamics, not official CARLA','forced tracker over frozen Fast candidates, not a live hybrid decision']}
    if qualified:
        record.update(contact_change_class=('identical' if results['fast']['contact']==results['alternative']['contact'] else
                      'prevented' if results['fast']['contact'] else 'introduced'),
                      min_clearance_delta_m=results['alternative']['min_clearance_m']-results['fast']['min_clearance_m'])
    _write(output/'fork-pair.json',record)
    return record


def _read_plan(output):
    path=output/'fork-plan.json'
    if _load(output/'fork-plan-integrity.json')!={'fork_plan_sha256':_digest(path)}:
        raise ValueError('Frozen fork plan changed')
    return _load(path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('freeze')
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--source-attempt',type=Path,required=True)
    p.add_argument('--frame',type=int,required=True)
    p.add_argument('--alternative',required=True)
    p.add_argument('--offered-attempt',type=Path)
    r=sub.add_parser('run-arm')
    r.add_argument('--arm',choices=_ROLES,required=True)
    r.add_argument('--wall-timeout-s',type=int,default=120)
    report=sub.add_parser('pair')
    for child in (p,r,report):
        child.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if args.action=='freeze':
            result=freeze(args.study,args.source_attempt,args.frame,args.alternative,args.output.resolve(),args.offered_attempt)
        elif args.action=='run-arm':
            result=execute(args.output.resolve(),args.arm,args.wall_timeout_s)
        else:
            result=pair(args.output.resolve())
    except (OSError,ValueError,TypeError,KeyError) as exc:
        parser.exit(2,f'fork replay: {exc}\n')
    print(json.dumps({k:v for k,v in result.items() if k!='fork_execution'},ensure_ascii=False,indent=2,sort_keys=True))
    return 0 if args.action in ('freeze','pair') or result['tracking_verified'] else 2


if __name__=='__main__':
    sys.exit(main())
