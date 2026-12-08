"""Local Webots vehicle controller. The model sees only the sensor wire.

The Webots controller owns the simulator tick; the frozen MV model stays in
its existing isolated subprocess. No Supervisor world state is read here.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from math import asin, atan2, cos, degrees, hypot, isclose, isfinite, pi, sin, sqrt
import os
from pathlib import Path
import sys
from time import monotonic_ns, sleep


PERIOD_MS = 50
PERIOD_NS = PERIOD_MS * 10**6
HISTORY_TICKS = 10
REAR_AXLE_UE = (-1.25, 0., -.36)
WHEELBASE_M = 2.85
WHEEL_ANGLE_LIMIT_RAD = .55
MAX_SPEED_MPS = 9.
# Direct, dimensionless commands for calibrated Webots driver interface.
STOP = (0., 0., 1.)  # steer, throttle, brake
NAV = ('MV_GPS', 'MV_IMU', 'MV_ACCEL')
IMAGE_TICKS = frozenset((9, 10, 11, 12, 19, 20, 21, 29, 30, 31, 39, 40, 41, 79, 80, 81, 119, 120, 121))
IMAGE_CAMERAS = ('CAM_F0',)  # all six at qualification points, front only on remaining predeclared ticks
ALL_IMAGE_TICKS = frozenset((10, 11, 30, 80))


def _json_bytes(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()


def _write_line(stream, value):
    stream.write(_json_bytes(value).decode() + '\n')


def _write_status(path, contents):
    path.write_bytes(_json_bytes(contents) + b'\n')


def _vec(values, count, label):
    if len(values) != count or not all(isfinite(x) for x in values):
        raise ValueError(f'Invalid sensor vector: {label}')
    return tuple(map(float, values))


def body_orientation(quaternion):
    x, y, z, w = _vec(quaternion, 4, 'IMU quaternion')
    norm = sqrt(x*x + y*y + z*z + w*w)
    if not .98 <= norm <= 1.02:
        raise ValueError('Nonunit IMU quaternion')
    x, y, z, w = (v / norm for v in (x, y, z, w))
    # Webots ENU and the sensor's x-forward, y-left, z-up body axes.
    roll = atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = asin(max(-1., min(1., 2*(w*y-z*x))))
    yaw = atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return roll, pitch, yaw


@dataclass(frozen=True)
class Capture:
    enu_xyz: tuple
    world_velocity: tuple
    imu_quaternion: tuple
    accelerometer_flu: tuple
    wheel_speed_mps: float | None
    yaw_enu_rad: float
    pose_ue: tuple
    motion_ue: tuple


def _capture(gps, imu, accelerometer, driver, previous_velocity):
    xyz = _vec(gps.getValues(), 3, 'GPS ENU')
    world_v = _vec(gps.getSpeedVector(), 3, 'GPS velocity')
    q = _vec(imu.getQuaternion(), 4, 'IMU quaternion')
    a = _vec(accelerometer.getValues(), 3, 'accelerometer')
    wheel = driver.getCurrentSpeed()/3.6
    # The Driver wheel estimate starts unavailable until differentiated joint
    # samples exist. GPS speed already provides the causal kinematic input.
    if not isfinite(wheel):
        wheel=None
    roll,pitch,yaw = body_orientation(q)
    # Flat road and no telemetry from privileged Supervisor objects. Use the
    # actual small tilts for the camera transforms instead of zeroing them.
    if abs(roll)>.24 or abs(pitch)>.24:
        raise ValueError('Tilt outside the calibrated local camera profile')
    c,s = cos(yaw),sin(yaw)
    speed_x,speed_y = c*world_v[0]+s*world_v[1],s*world_v[0]-c*world_v[1]
    world_a = (0.,0.,0.) if previous_velocity is None else tuple((x-y)*1000/PERIOD_MS for x,y in zip(world_v,previous_velocity))
    ax,ay = c*world_a[0]+s*world_a[1],s*world_a[0]-c*world_a[1]
    pose = (xyz[0],-xyz[1],xyz[2],-degrees(roll),degrees(pitch),-degrees(yaw))
    return Capture(xyz,world_v,q,a,wheel,yaw,pose,(speed_x,speed_y,ax,ay))


def _road_intent(sample, route, RouteIntent):
    # Only route waypoints authored for the SENSORS side, never actors. The
    # initial route family is straight and fixed; other routes require their
    # own qualified parities rather than goal-dependent commands.
    start,end,center = route
    x,y,_ = sample.enu_xyz
    remaining = max(0., end-max(start,x))
    ahead = min(end+.9,max(start,x)+min(6.,max(2.5,2.+abs(sample.motion_ue[0])*.65)))
    dx,dy = ahead-x,center-y
    c,s = cos(sample.yaw_enu_rad),sin(sample.yaw_enu_rad)
    return RouteIntent(c*dx+s*dy, -s*dx+c*dy, remaining,6.)


def _common_control(command, speed_mps):
    steer,throttle,brake=command
    if (not all(isfinite(x) for x in command) or abs(steer)>1. or not 0.<=throttle<=1. or not 0.<=brake<=1.
            or (throttle>0. and brake>0.) or not isfinite(speed_mps)):
        raise ValueError('Invalid normalized actuator request')
    if speed_mps>MAX_SPEED_MPS or speed_mps<-.1:
        steer,throttle,brake=STOP
    return {'steer_rad':steer*WHEEL_ANGLE_LIMIT_RAD,'throttle':throttle,'brake':brake,'gear':1}


def _set(driver, actuator):
    driver.setGear(actuator['gear'])
    driver.setSteeringAngle(actuator['steer_rad'])
    driver.setThrottle(actuator['throttle'])
    driver.setBrakeIntensity(actuator['brake'])


def _readback(driver):
    return {'steer_rad':driver.getSteeringAngle(),'throttle':driver.getThrottle(),
            'brake':driver.getBrakeIntensity(),'gear':driver.getGear()}


def _matches_actuator(actual,requested):
    # Webots readback exposes the actual steering angle, not its setpoint.
    # There is transient lag while the wheel turns. For nonzero targets a
    # same-direction response suffices; exact torque request is verified.
    if not all(actual[k] is not None and isfinite(actual[k]) for k in requested):
        return False
    exact = all(isclose(actual[k],requested[k],abs_tol=1e-8,rel_tol=0.) for k in ('gear','throttle','brake'))
    angle,want=actual['steer_rad'],requested['steer_rad']
    bounded_steering=abs(angle)<=.75 and (abs(want)<1e-8 or angle*want>0.)
    return exact and bounded_steering


def _probe_command(frame,probe='calibration'):
    if probe=='straight_contact':
        return (0.,.32,0.)
    if probe!='calibration':
        raise ValueError('Unknown P-only actuator qualification variant')
    if frame < 20:
        return (0.,.20,0.)
    if frame < 35:
        return (-.24,.15,0.)
    return (0.,0.,.40)


def _save_images(Image, directory, image_log, frame, digest, names, bgra, hashes, width, height):
    for key,pixels in zip(names,bgra):
        if key not in IMAGE_CAMERAS and frame not in ALL_IMAGE_TICKS:
            continue
        path = (directory / f'{frame:04d}-{key}.jpg')
        with path.open('xb') as f:
            Image.frombytes('RGB',(width,height),pixels,'raw','BGRX').save(f,format='JPEG',quality=84)
        _write_line(image_log,{'frame_id':frame,'observation_sha256':digest,'camera':key,
                    'path':f'images/{path.name}','sha256':sha256(path.read_bytes()).hexdigest(),
                    'camera_sha256':hashes[key],'unannotated':True})


class DecisionLink:
    def __init__(self,supervisor,paced,journal=None):
        self.supervisor=supervisor
        self.paced=paced
        self.journal=journal
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mv-webots-wire') if paced else None
        self.pending=None
        self.slots={}
        self.count=0

    def _exchange(self,packet):
        self.count+=1
        opened=monotonic_ns()
        deadline=opened/1e9 + (60. if self.count==1 else 12.)
        if self.journal is not None:
            self.journal.request_begin(packet.stamp.frame,packet.sha256,opened)
        reply=self.supervisor.exchange(packet,deadline_s=deadline)
        return packet,reply,opened,monotonic_ns()

    def _record(self,value):
        packet,reply,opened,received=value
        row=self.slots.pop(packet.stamp.frame)
        row.update(wire_exchange_ns={'opened':opened,'received':received},wire_status=reply.status,
                   transport_status=self.supervisor.retired_reason)
        if self.journal is not None:
            self.journal.request_end(packet.stamp.frame,packet.sha256,received,reply.status,
                                     self.supervisor.retired_reason)
        return value

    def sample(self,packet,record):
        if self.pending is not None and self.pending.done():
            self._record(self.pending.result())
            self.pending=None
        if self.pending is not None or self.supervisor.retired_reason is not None:
            return None
        frame=packet.stamp.frame
        self.slots[frame]=record
        record['wire_sha256']=packet.sha256
        if self.pool is None:
            return self._record(self._exchange(packet))
        self.pending=self.pool.submit(self._exchange,packet)
        return None

    def ready_same_tick(self,frame,commit_ns):
        if self.pending is None or not self.pending.done():
            return None
        value=self._record(self.pending.result())
        self.pending=None
        p,_,_,ready=value
        return value if p.stamp.frame==frame and ready<=commit_ns else None

    def drain(self):
        if self.pool is not None:
            if self.pending is not None:
                self._record(self.pending.result())
                self.pending=None
            self.pool.shutdown(wait=True,cancel_futures=True)


def _note_applied(previous,now,driver):
    if previous is None:
        return
    actual = {k:v if isfinite(v) else None for k,v in _readback(driver).items()}
    previous['actuator_readback']=actual
    previous['next_sensor']={'frame_id':now['frame_id'],'pose_xyz_rpy_ue':now['pose_xyz_rpy_ue'],
                             'pose_xyz_enu':now['pose_xyz_enu'],'camera_sha256':now['camera_sha256']}
    previous['command_applied']=(_matches_actuator(actual,previous['actuator'])
                                 and now['frame_id']==previous['frame_id']+1)


def _route(argv):
    if len(argv)!=2:
        raise ValueError('Webots driver requires exactly one route-only controller argument')
    raw=json.loads(argv[1])
    if type(raw) is not dict or set(raw)!={'start_x_m','finish_x_m','center_y_m'}:
        raise ValueError('Driver expected a trusted straight-route navigation plan, not scenario truth')
    start,finish,center=_vec([raw['start_x_m'],raw['finish_x_m'],raw['center_y_m']],3,'route')
    if not -5. <= start<finish<=100. or not -5.<=center<=5.:
        raise ValueError('Route outside local validated road')
    return start,finish,center


def run():
    repo=Path(os.environ['MV_WEBOTS_REPO']).resolve(strict=True)
    output=Path(os.environ['MV_WEBOTS_ATTEMPT']).resolve(strict=True)
    mode=os.environ['MV_WEBOTS_MODE']
    seed=int(os.environ['MV_WEBOTS_SEED'])
    paced=os.environ.get('MV_WEBOTS_PACED','0')=='1'
    stride=int(os.environ.get('MV_WEBOTS_OBSERVATION_STRIDE','10'))
    if mode!='P' and not paced and stride!=HISTORY_TICKS:
        raise ValueError('This route profile pins model sampling to the 0.5 s capture history')
    save_images=os.environ.get('MV_WEBOTS_SAVE_IMAGES','1')=='1'
    journal_enabled=os.environ.get('MV_LOCKSTEP_TRACE_JOURNAL')=='1'
    if journal_enabled and paced:
        raise ValueError('This journal profile is for synchronous lockstep episodes only')
    if mode not in ('P','A','B','C','D') or not 0<=seed<=1_000_000 or paced and mode not in ('A','D'):
        raise ValueError('Expected probe P, lockstep A/B/C/D, or independent A/D')
    # No scenario geometry/state, actor metadata, evaluator file or labels
    # are consumed here or passed to the frozen model process.
    sys.path.insert(0,str(repo/'scripts/bench2drive'))
    from carla_wire import CAMERA_NAMES,CAMERA_BYTES,FrameStamp,NavFix,RawObservation,RouteIntent
    from carla_frame_supervisor import FrameSupervisor
    from PIL import Image
    from vehicle import Driver

    driver=Driver()
    if driver.getBasicTimeStep()!=PERIOD_MS:
        raise RuntimeError('Expected a 50 ms Webots physics grid')
    route=_route(sys.argv)
    cams={name:driver.getDevice(name) for name in CAMERA_NAMES}
    gps,imu,accel=(driver.getDevice(name) for name in NAV)
    if any(item is None for item in (*cams.values(),gps,imu,accel)):
        raise RuntimeError('Missing Webots camera or navigation sensor')
    # Local A–D: even if model service runs at lower sampled rate, no change
    # to the optics or sensor tick count between the four arms.
    for camera in cams.values():
        if (camera.getWidth(),camera.getHeight())!=(1600,900) or not isclose(camera.getFov(),pi/2,abs_tol=1e-9,rel_tol=0.):
            raise RuntimeError('Webots camera does not satisfy the stock sensor interface')
    for sensor in (*cams.values(),gps,imu,accel):
        sensor.enable(PERIOD_MS)
    _set(driver,_common_control(STOP,0.))
    trace=[]
    directory=output/'images'
    directory.mkdir()
    last=STOP
    held_id=None
    source_frame=None
    prior_velocity=None
    termination='webots_exit'
    session='mv-webots-local-r2027a'
    link=None
    with ExitStack() as stack:
        journal=None
        if journal_enabled:
            from trace_journal import TraceJournal

            journal=stack.enter_context(TraceJournal(output/'driver-events.jsonl'))
        image_log=stack.enter_context((output/'images.jsonl').open('x',encoding='utf-8'))
        if mode!='P':
            manifest=Path(os.environ['MV_WEBOTS_WORKER_MANIFEST']).resolve(strict=True)
            launch=[str(repo/'scripts/bench2drive/native_worker_launcher.py'),'--worker','--manifest',str(manifest),
                    '--session',session,'--rear-axle-in-actor-ue-m',*map(str,REAR_AXLE_UE),'--pinhole-verified',
                    '--reply-budget-s','8.','--slow-budget-s','.3' if paced else '4.',
                    '--study-mode',mode,'--study-seed',str(seed),'--trace-frames','--study-capture-bank',
                    '--steering-calibration',str(WHEELBASE_M),str(WHEEL_ANGLE_LIMIT_RAD),'0.',str(MAX_SPEED_MPS)]
            if not paced:
                launch.extend(('--same-frame-wait-s','3.8','--paused-simulator'))
            if os.environ.get('MV_OCI_MODEL') == '1':
                if sys.platform != 'linux' or not Path('/bridge/ready.json').is_file():
                    raise RuntimeError('No sealed Linux model socket for this episode')
                launch = [sys.executable, '-I', '-B', str(repo/'tools/webots/headless/wire_relay.py')]
            log=stack.enter_context((output/'worker.log').open('xb'))
            sov=stack.enter_context(FrameSupervisor(launch,allow_steering=True,stderr_file=log))
            link=DecisionLink(sov,paced,journal)
            stack.callback(link.drain)
        main_origin=None
        previous_row=None
        for _ in range(600):
            if driver.step()==-1:
                break
            capture_ns=monotonic_ns()
            sim=driver.getTime()
            frame=round(sim*1000/PERIOD_MS)
            if not isclose(sim,frame*PERIOD_MS/1000,abs_tol=1e-6,rel_tol=0.) or frame<1:
                raise RuntimeError('Webots observer diverged from the fixed capture clock')
            if previous_row is not None and frame!=previous_row['frame_id']+1:
                raise RuntimeError('Dropped a Webots physics tick while receiving the SENSORS stream')
            if main_origin is None:
                main_origin=capture_ns
            stamp=FrameStamp(session,frame,round(sim*1e6))
            capture=_capture(gps,imu,accel,driver,prior_velocity)
            prior_velocity=capture.world_velocity
            pixels=tuple(cams[name].getImage() for name in CAMERA_NAMES)
            if not all(type(data) is bytes and len(data)==CAMERA_BYTES for data in pixels):
                raise RuntimeError('Expected six complete Webots BGRA images')
            hashes={k:sha256(p).hexdigest() for k,p in zip(CAMERA_NAMES,pixels)}
            intent=_road_intent(capture,route,RouteIntent)
            packet=None
            row={'frame_id':frame,'sim_time_s':sim,'capture_ns':capture_ns,'wire_sha256':None,
                 'sensor_count':9,'sensor_roster':[*CAMERA_NAMES,*NAV],'camera_sha256':hashes,
                 'pose_xyz_rpy_ue':capture.pose_ue,'pose_xyz_enu':capture.enu_xyz,'motion_ue':capture.motion_ue,
                 'imu_quaternion':capture.imu_quaternion,'acceleration_flu_mps2':capture.accelerometer_flu,
                 'wheel_speed_mps':capture.wheel_speed_mps,'command_applied':False,'status':'not_sampled',
                 'route_intent':[intent.forward_m,intent.left_m,intent.remaining_m,intent.approach_speed_mps],
                 'transport_status':None,'wire_exchange_ns':None,'dropped':False}
            # Canonical across modes/attempt roots; includes exactly the
            # observations supplied to navigation/model plus visible inputs.
            digest=sha256(_json_bytes([hashes, capture.pose_ue,capture.motion_ue,row['route_intent']])).hexdigest()
            row['observation_sha256']=digest
            if journal is not None:
                journal.capture(row)
            _note_applied(previous_row,row,driver)
            if journal is not None and previous_row is not None:
                journal.readback(previous_row)
            if save_images and frame in IMAGE_TICKS:
                _save_images(Image,directory,image_log,frame,digest,CAMERA_NAMES,pixels,hashes,1600,900)
            if mode=='P':
                last,held_id,source_frame = _probe_command(frame,os.environ.get('MV_WEBOTS_PROBE','calibration')),f'probe-{frame}',frame
                kind,origin = 'probe','scripted_probe'
                row['status']='scripted_probe'
            else:
                kind,origin = ('held','fast') if held_id is not None else ('protective','protective')
                # Route effect uses a declared sampled-and-held 2 Hz control
                # profile with 20 Hz physics. The continuous diagnostic
                # instead offers every input without waiting for the worker.
                if paced or frame%stride==1:
                    packet=RawObservation(NavFix(stamp,capture.pose_ue,capture.motion_ue),pixels,intent)
                    result=link.sample(packet,row)
                    if paced:
                        end=(main_origin+(frame-trace[0]['frame_id'] if trace else 0)*PERIOD_NS
                             + PERIOD_NS//2)
                        delay=(end-monotonic_ns())/1e9
                        if delay>0.:
                            sleep(delay)
                        result=link.ready_same_tick(frame,end)
                    if result is None:
                        row['status']='unserved_or_late'
                        row['dropped']=True
                        last,held_id,source_frame=STOP,None,None
                        kind,origin='protective','protective'
                    else:
                        _,reply,_,_ = result
                        row['status']=reply.status
                        if reply.status=='candidate':
                            last,held_id,source_frame=reply.control,str(frame),frame
                            kind,origin='new_plan','slow' if reply.lease is not None else 'fast'
                        else:
                            last,held_id,source_frame=STOP,None,None
                            kind,origin='protective','protective'
            actuator=_common_control(last,capture.motion_ue[0])
            if actuator['throttle']!=last[1] or actuator['brake']!=last[2] or actuator['steer_rad']!=last[0]*WHEEL_ANGLE_LIMIT_RAD:
                kind,origin='protective','protective'
                row['status']='local_motion_limit'
            _set(driver,actuator)
            row['actuator']=actuator
            row['command']={'kind':kind,'origin':origin,'id':held_id if kind!='protective' else f'protective-{frame}',
                            'values':[last[1],last[2],last[0]],'applied_ns':monotonic_ns(),
                            'source_frame_id':source_frame if kind!='protective' else None}
            if journal is not None:
                journal.issued(row)
            trace.append(row)
            previous_row=row
        else:
            termination='controller_tick_limit'
    if journal_enabled:
        return  # The referee seals the measured prefix before asking Webots to quit.
    with (output/'trace.jsonl').open('x',encoding='utf-8') as stream:
        for row in trace:
            _write_line(stream,row)
    parsed = {'scope':'webots_local','mode':mode,'seed':seed,'status':termination,'capture_frames':len(trace),
              'command_ticks_with_next_sensor_readback':sum(r['command_applied'] for r in trace),'paced':paced}
    _write_status(output/'driver-status.json',parsed)
    if trace:
        first,last_row=trace[0],trace[-1]
        _write_status(output/'timing-profile.json',{'schema_version':1,'scope':'webots_local','mode':mode,
            'engine':'Webots R2027a','profile_id':'webots-local-fixed20' if paced else 'webots-local-lockstep20-sampled2',
            'observation_stride_ticks':1 if paced or mode=='P' else stride,'image_capture_enabled':save_images,
            'workload_sha256':sha256(_json_bytes([os.environ['MV_WEBOTS_SCENARIO'],seed,route,'stock-6-cameras'])).hexdigest(),
            'clock':'monotonic_ns','independent_tick':paced,'wait_for_slow':not paced and mode in ('C','D'),
            'input_hz':20.,'warmup_frames':min(10,len(trace)-1),
            'main_start_ns':main_origin+min(10,len(trace)-1)*PERIOD_NS if paced else trace[min(10,len(trace)-1)]['capture_ns'],
            'main_end_ns':main_origin+len(trace)*PERIOD_NS if paced else last_row['capture_ns']+PERIOD_NS,
            'main_input_frames':len(trace)-min(10,len(trace)-1),
            'first_frame_id':first['frame_id'],'input_frames':len(trace),'max_capture_jitter_ms':12.,
            'physics_area':'synchronous Webots step; independent from worker in paced mode only'})


if __name__=='__main__':
    run()
