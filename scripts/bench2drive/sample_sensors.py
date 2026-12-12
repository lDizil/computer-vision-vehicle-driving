"""Exercise the Bench2Drive-shaped SENSORS adapter with the real local plant and worker.

No CARLA server or benchmark evaluator runs. Only the upstream adapter's Python
types and GameTime are substituted. Each physics tick renders six real images
from the local OcclusionWireWorld, and feeds physical ego observations as GNSS,
compass and speed through the production sensor-only NavFix producer.
"""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import importlib
import json
from math import atan, degrees, isclose, pi, radians, sinh
from pathlib import Path
import sys
from time import perf_counter, sleep
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from carla_navfix import GPS, IMU, SPEED, _EARTH_RADIUS_M
from carla_wire import CAMERA_NAMES, CAMERA_SHAPE, FRAME_PERIOD_US
from paced_handover import _PacedWorld
from reactive_occlusion_world import OCCLUSION_BRANCHES
from reactive_wire_world import OBSERVATION_STRIDE_TICKS, REAR_AXLE_IN_ACTOR_UE_M


_FRAME_S = FRAME_PERIOD_US / 1e6
_STRIDE = OBSERVATION_STRIDE_TICKS
_PRIOR_FRAME = 1  # Frame 0 is the PlanarNavFixProducer origin/warmup.
_HANDOVER_FRAME = _PRIOR_FRAME + _STRIDE
_START_SPEED = 5.
_START_X = -_HANDOVER_FRAME*_FRAME_S*_START_SPEED
_STOP = (0.,0.,1.)
_COAST = (0.,0.,0.)
_IDS = tuple(CAMERA_NAMES) + (GPS, IMU, SPEED)
_WORKER_PREFIX = 'MV_FRAME_TRACE '
# Trapezoidal velocity integration differs when a brake step reaches zero
# mid-tick. A 6 m/s² stop contributes at most A*dt²/8 = 1.875 mm per tick;
# independent GNSS fuses that residual with 0.5 s time constant.
_NAV_ERROR_LIMIT_M = .02


class GameTime:
    frame = None

    @classmethod
    def get_frame(cls):
        return cls.frame


class AutonomousAgent:
    def __init__(self, _host, _port, _debug=False):
        if self.get_hero() is not None:
            raise RuntimeError('Model requested unavailable simulator actor state')


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _load_adapter():
    if 'mv_bench2drive_agent' in sys.modules:
        raise RuntimeError('Use a fresh driver process for the evaluator-shaped imports')
    with patch.dict(sys.modules, {
        'carla': _module('carla', VehicleControl=SimpleNamespace),
        'leaderboard.autoagents.autonomous_agent': _module(
            'leaderboard.autoagents.autonomous_agent', AutonomousAgent=AutonomousAgent,
            Track=SimpleNamespace(SENSORS='SENSORS')),
        'srunner.scenariomanager.timer': _module('srunner.scenariomanager.timer', GameTime=GameTime),
    }):
        return importlib.import_module('mv_bench2drive_agent')


def make_world(branch):
    world=_PacedWorld(branch,session='mv-sampled-physics',approach='long',camera_profile='near_stereo')
    world._ego.x_m=_START_X
    world._ego.speed_mps=_START_SPEED
    # Keep the original scene geometry and physical timing relative to x=0.
    world._approach=replace(world._approach,exit_tick=world._approach.exit_tick+_HANDOVER_FRAME,
                            deadline_ticks=world._approach.deadline_ticks+_HANDOVER_FRAME)
    world._first_visible_us=None
    world._first_visibility_cameras=()
    world._sample_visibility()
    return world


def make_callback(packet):
    frame=packet.stamp.frame
    x,y,z,roll,pitch,yaw=packet.navigation.pose_xyz_rpy_ue
    velocity,lateral,ax,ay=packet.navigation.motion_ue
    if any(v != 0. for v in (roll,pitch,lateral)):
        raise RuntimeError('The fixture has a straight planar camera/navigation profile')
    # Inverse of the lat=0 Mercator map used by PlanarNavFixProducer. Camera
    # inputs and navigation come from the same world pose; no actor truth.
    lat,lon=degrees(atan(sinh(-y/_EARTH_RADIUS_M))),degrees(x/_EARTH_RADIUS_M)
    compass=(radians(yaw)+pi/2.)%(2.*pi)
    sensors=dict(zip(CAMERA_NAMES,((frame,memoryview(raw).cast('B',shape=CAMERA_SHAPE))
                                   for raw in packet.bgra),strict=True))
    sensors[GPS]=(frame,(lat,lon,z))
    sensors[IMU]=(frame,(ax,ay,0.,0.,0.,0.,compass))
    sensors[SPEED]=(frame,{'speed':velocity})
    return sensors


class ExchangeTap:
    """Record inputs/outputs without producing or modifying a response."""

    def __init__(self, delegate):
        self.delegate = delegate
        self.last = None

    @property
    def retired_reason(self):
        return self.delegate.retired_reason

    def exchange(self,packet,*,deadline_s):
        if self.last is not None:
            raise RuntimeError('Multiple exchanges in one SENSORS callback')
        start=perf_counter()
        reply=self.delegate.exchange(packet,deadline_s=deadline_s)
        end=perf_counter()
        self.last=(packet,reply,end-start)
        return reply

    def close(self):
        return self.delegate.close()


def _issued_status(before,after):
    new=after-before
    if sum(new.values())!=1:
        raise RuntimeError('Each completed evaluator callback must issue exactly one disposition')
    return next(iter(new))


def _hex_views(packet):
    return {name:sha256(raw).hexdigest() for name,raw in zip(CAMERA_NAMES,packet.bgra,strict=True)}


def _checked_capture(sent, physical, action, frame_status):
    packet,reply,took=sent
    if packet.stamp.frame!=physical.stamp.frame or packet.stamp.sim_us!=physical.stamp.sim_us:
        raise RuntimeError('The frame supervisor sent a different capture tick')
    if packet.bgra!=physical.bgra:
        raise RuntimeError('The adapter must send all six freshly rendered camera bodies unchanged')
    as_observed=packet.navigation.pose_xyz_rpy_ue
    actual=physical.navigation.pose_xyz_rpy_ue
    x_error=as_observed[0]-(actual[0]-_START_X)
    if (abs(x_error)>_NAV_ERROR_LIMIT_M or not all(isclose(a,b,abs_tol=1e-8,rel_tol=0.) for a,b in
                                                 zip(as_observed[1:],actual[1:],strict=True))):
        raise RuntimeError('Filtered sensor odometry exceeded the straight-plant numerical bound')
    if not (isclose(packet.navigation.motion_ue[0], physical.navigation.motion_ue[0], abs_tol=1e-8)
            and reply.stamp==packet.stamp and reply.source_sha256==packet.sha256):
        raise RuntimeError('Speedometer or reply lost the current capture')
    actual_reply=(frame_status,action)
    primary=(reply.status,reply.control)
    fallback=(reply.lease.fallback_status,reply.lease.fallback_control) if reply.lease is not None else None
    if actual_reply!=primary and actual_reply!=fallback:
        raise RuntimeError('The adapter did not issue either permitted choice for this current sample')
    return {
        'frame':packet.stamp.frame,'capture_us':packet.stamp.sim_us,'session':packet.stamp.session,
        'wire_sha256':packet.sha256,'camera_sha256':_hex_views(packet),'wire_wall_s':took,
        'native_reply_status':reply.status,'native_reply_control':reply.control,
        'nav_pose_xyz_rpy_ue':as_observed,'nav_motion_ue':packet.navigation.motion_ue,
        'nav_longitudinal_error_m':x_error,
        'adapter_accepted_reply':actual_reply==primary,
    }


def drive(agent,tap,world,scored_ticks,*,trace=None,captures=None):
    checks=agent.sensors()
    if tuple(x['id'] for x in checks)!=_IDS or agent.track!='SENSORS':
        raise RuntimeError('The adapter selected an unexpected sensor contract or track')
    # Deliberately pass no waypoints or references to scenario actor state.
    agent.set_global_plan([],[])
    trace=[] if trace is None else trace
    captures=[] if captures is None else captures
    last_issue=None
    previous_counts=Counter()
    before=perf_counter()
    while world.termination is None and world.ticks < _HANDOVER_FRAME + scored_ticks:
        frame=world.ticks
        started=perf_counter()
        physical=world.observe()
        render_wall=perf_counter()-started
        GameTime.frame=frame
        started=perf_counter()
        control=agent.run_step(make_callback(physical),physical.stamp.sim_us/1e6)
        callback_wall=perf_counter()-started
        action=(control.steer,control.throttle,control.brake)
        status=_issued_status(previous_counts,agent._counts)
        previous_counts=agent._counts.copy()
        sent,tap.last=tap.last,None
        should_send=frame>=_PRIOR_FRAME and (frame-_PRIOR_FRAME)%_STRIDE==0
        if should_send!=(sent is not None):
            raise RuntimeError('Unexpected frame supervisor call outside the frozen sampling lattice')
        if sent is not None:
            capture=_checked_capture(sent,physical,action,status)
            if frame==_PRIOR_FRAME and (status,action)!=('no_decision',_STOP):
                raise RuntimeError('The first sampled observation has no worker history')
            last_issue=(frame,action)
            captures.append(capture)
        elif frame==0:
            if (status,action)!=('nav_warmup',_STOP):
                raise RuntimeError('First callback must not issue a candidate without navigation')
        elif (last_issue is None or not 1<=frame-last_issue[0]<_STRIDE or action!=last_issue[1]):
            raise RuntimeError('The held command was changed or outlived its originating sample')

        # A separate, recorded synthetic prehistory moves at the prescribed
        # 5 m/s. Do not count those external coast ticks as decisions of models.
        warm=frame<_HANDOVER_FRAME
        applied=_COAST if warm else action
        state=world.state()
        if frame==_HANDOVER_FRAME and (not isclose(state['pose_xyz_rpy_ue'][0],0.,abs_tol=1e-8)
                                     or not isclose(state['motion_ue'][0],_START_SPEED)):
            raise RuntimeError('Scored handover lost the original start pose or speed')
        world.advance_one(applied)
        trace.append({'frame':frame,'sim_us':physical.stamp.sim_us,'validated_sensor_count':len(_IDS),
                      'renderer_sha256':physical.sha256,'render_wall_s':render_wall,
                      'sampled':should_send,'callback_wall_s':callback_wall,'status':status,
                      'issued_control':action,'applied_control':applied,'external_prehistory':warm,
                      'originating_sample_frame':last_issue[0] if last_issue else None,
                      'before':state,'after':world.state()})
    for previous,current in zip(captures,captures[1:]):
        current['changed_camera_names_from_previous_sample']=[
            name for name in CAMERA_NAMES if current['camera_sha256'][name]!=previous['camera_sha256'][name]]
    elapsed=max(0,world.ticks-_HANDOVER_FRAME)*FRAME_PERIOD_US
    return {
        'schema':'mv-native-sampled-sensors-v1',
        'scope':'local synthetic lockstep physics through the real SENSORS adapter; no CARLA server or wall pacing',
        'handover_frame':_HANDOVER_FRAME,'prehistory_wire_frame':_PRIOR_FRAME,
        'physics_step_us':FRAME_PERIOD_US,'observation_stride_ticks':_STRIDE,
        'exchanged_frames':[x['frame'] for x in captures],
        'observations':captures,'callbacks':trace,
        'confirmed_sensor_ids':list(_IDS),'physics_terminal':world.termination,
        'metrics':world.metrics()|{'scored_elapsed_us':elapsed},
        'experiment_stop':'plant_terminal' if world.termination is not None else 'diagnostic_horizon',
        'callback_counts':dict(previous_counts),'wall_total_s':perf_counter()-before,
    }


def _read_worker_trace(path):
    return [json.loads(line[len(_WORKER_PREFIX):]) for line in path.read_text().splitlines()
            if line.startswith(_WORKER_PREFIX)]


def attach_trace(result,path,mode):
    # Allow stderr to catch up with the completed last reply before close.
    expected=result['exchanged_frames']
    stop=perf_counter()+1.
    while True:
        worker=_read_worker_trace(path)
        if len(worker)>=len(expected) or perf_counter()>=stop:
            break
        sleep(.01)
    if [row['frame'] for row in worker]!=expected:
        raise RuntimeError('Worker logs lost one or more exchanges')
    previous=None
    actual_slow=0
    callbacks={row['frame']:row for row in result['callbacks']}
    for motion,issued in zip(result['observations'],worker,strict=True):
        if (issued['mode']!=mode or issued['sim_us']!=motion['capture_us'] or issued['session']!=motion['session']
                or issued['source_sha256']!=motion['wire_sha256']):
            raise RuntimeError('Worker trace does not bind to the exact selected images and NavFix')
        actual=callbacks[motion['frame']]
        correct=(actual['status'],tuple(actual['applied_control']))
        source=(issued['status'],tuple(issued['control']))
        lease=issued.get('lease')
        if not actual['external_prehistory']:
            if correct!=source and (lease is None or correct!=(lease['status'],tuple(lease['control']))):
                raise RuntimeError('Plant input was neither the worker decision nor its same-frame fallback')
            if correct==source and lease is not None and (lease['status'],tuple(lease['control']))!=source:
                actual_slow+=1
        if previous is not None and issued.get('worker_status')=='missing_history':
            raise RuntimeError('Worker lost historical context on an exact sampled frame')
        motion['worker']=issued
        previous=issued
    result['accepted_slow_changed_commands']=actual_slow


def _native_config(root,launcher,manifest,mode,frame_budget,slow_budget,same_frame_wait,effort_guard=False):
    return dict(project_root=str(root),worker_launch={'launcher':str(launcher),'manifest':str(manifest)},
                rear_axle_in_actor_ue_m=list(REAR_AXLE_IN_ACTOR_UE_M),planar_verified=True,
                pinhole_verified=True,steering_calibration=None,startup_budget_s=60.,
                frame_budget_s=frame_budget,slow_budget_s=slow_budget,
                same_frame_wait_s=same_frame_wait,synchronous_wait_verified=True,
                observation_stride_ticks=_STRIDE,slow_mode=mode,camera_profile='near_stereo',
                limit_slow_forward_effort=effort_guard)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('branch',choices=OCCLUSION_BRANCHES)
    parser.add_argument('mode',choices=('fast','forward-zone','timed'))
    parser.add_argument('--launcher',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--scored-ticks',type=int,default=260)
    parser.add_argument('--frame-budget-s',type=float)
    parser.add_argument('--slow-budget-s',type=float,default=6.)
    parser.add_argument('--same-frame-wait-s',type=float,default=0.)
    parser.add_argument('--limit-slow-forward-effort',action='store_true')
    args=parser.parse_args(argv)
    if not 11<=args.scored_ticks<=260:
        parser.error('Allow at least two scored inference samples and at most the frozen 13 s horizon')
    if args.same_frame_wait_s and args.mode!='timed':
        parser.error('An intentional synchronous wait is only available as a timed diagnostic')
    adapter=_load_adapter()
    root=Path(adapter.__file__).resolve().parents[2]
    launcher,manifest=(p.resolve(strict=True) for p in (args.launcher,args.manifest))
    spec=json.loads(manifest.read_text())
    if Path(spec['repository']).resolve(strict=True)!=root:
        raise ValueError('Load the evaluator, renderer and model worker from one frozen repository')
    budget=5. if args.mode=='timed' else 1.
    output=args.output_dir.resolve()
    output.mkdir(mode=0o700,parents=False,exist_ok=False)
    config_path=output/'agent-config.json'
    worker_log=output/'worker.log'
    profile=_native_config(root,launcher,manifest,args.mode,
        args.frame_budget_s if args.frame_budget_s is not None else budget,args.slow_budget_s,args.same_frame_wait_s,
        args.limit_slow_forward_effort)
    config_path.write_text(json.dumps(profile,indent=2,sort_keys=True)+'\n')

    owner=adapter.FrameSupervisor
    taps=[]
    trace=[]
    captures=[]
    with worker_log.open('xb') as diag:
        def capture_only(argv,**kwargs):
            if taps or kwargs.get('stderr_file') is not None or '--trace-frames' in argv:
                raise RuntimeError('Expected one process and one diagnostic file')
            kwargs['stderr_file']=diag
            tap=ExchangeTap(owner([*argv,'--trace-frames'],**kwargs))
            taps.append(tap)
            return tap

        with patch.object(adapter,'FrameSupervisor',side_effect=capture_only):
            agent=adapter.MVBench2DriveAgent('unused',0)
            try:
                agent.setup(str(config_path))
                result=drive(agent,taps[0],make_world(args.branch),args.scored_ticks,
                             trace=trace,captures=captures)
                attach_trace(result,worker_log,args.mode)
            except Exception as exc:
                (output/'incomplete.json').write_text(json.dumps({
                    'status':'failed','failure_type':type(exc).__name__,'failure':str(exc),
                    'observations_before_failure':captures,'callbacks_before_failure':trace,
                    'retired_reason':taps[0].retired_reason if taps else None,
                },sort_keys=True,allow_nan=False,indent=2)+'\n')
                raise
            finally:
                agent.destroy()

    result.update(branch=args.branch,mode=args.mode,
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),held_synchronous_clock=True)
    src=json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+'\n'
    (output/'result.json').write_text(src)
    print(json.dumps({'sha256':sha256(src.encode()).hexdigest(),'branch':args.branch,'mode':args.mode,
                      'callbacks':len(result['callbacks']),'exchanged_frames':result['exchanged_frames'],
                      'metrics':result['metrics'],'accepted_slow_changed_commands':result['accepted_slow_changed_commands']},
                     sort_keys=True),flush=True)


if __name__=='__main__':
    main()
