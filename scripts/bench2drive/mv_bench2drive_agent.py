"""Bench2Drive 0.0.4 SENSORS adapter; evaluator side, Python 3.7."""

from collections import Counter
from hashlib import sha256
import json
import os
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from re import ASCII, fullmatch
from time import monotonic
from uuid import uuid4

import carla
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.timer import GameTime

from carla_frame_supervisor import FrameSupervisor
from carla_navfix import GPS, IMU, SPEED, PlanarNavFixProducer, SENSOR_IDS as NAV_IDS
from carla_route_plan import GpsRoutePlan, calibrated_route_pace
from carla_wire import (
    CAMERA_NAMES, CAMERA_PROFILES, MAX_STUDY_WAIT_S, LONGITUDINAL_PROFILE_FIELDS, OVERLAP_LAB_PROFILES, camera_sensor_specs, pack_sensors, resolve_reply,
    validate_camera_frame,
)


_ALL_IDS = frozenset(CAMERA_NAMES) | NAV_IDS
_STOP = (0., 0., 1.)
_BINDING_FAILURES = frozenset(('stale_frame', 'invalid_timing', 'deadline_expired'))
_CONFIG_KEYS = frozenset((
    'project_root',
    'rear_axle_in_actor_ue_m', 'planar_verified', 'pinhole_verified', 'steering_calibration',
    'startup_budget_s', 'frame_budget_s', 'slow_budget_s',
))
_DIRECT_WORKER_KEYS = frozenset(('worker_python','factory','factory_import_root'))
_OPTIONAL_KEYS = _DIRECT_WORKER_KEYS | frozenset((
    'worker_launch', 'observation_stride_ticks', 'same_frame_wait_s', 'synchronous_wait_verified',
    'slow_mode', 'camera_profile', 'stereo_restart', 'limit_slow_forward_effort', 'study_mode',
    'steering_max_command', 'longitudinal_calibration', 'occlusion_threshold',
))


def get_entry_point():
    return 'MVBench2DriveAgent'


class MVBench2DriveAgent(AutonomousAgent):
    def __init__(self, carla_host, carla_port, debug=False):
        self._loop = None
        self._counts = Counter()
        self._route = None
        super().__init__(carla_host, carla_port, debug)
        self.track = Track.SENSORS

    def get_hero(self):
        # Upstream __init__ calls this hook. The SENSORS agent does not read actors.
        return None

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # Deliberately discard the world-coordinate objects. The study only
        # receives the GPS plan explicitly allowed in the SENSORS track.
        self._route = global_plan_gps

    def setup(self, path_to_conf_file):
        if self._loop is not None:
            raise RuntimeError('One setup per Bench2Drive agent instance')
        # 0.0.4 appends "+save_name" to --agent-config, repeatedly across routes.
        self._loop = _load_loop(path_to_conf_file.partition('+')[0], uuid4().hex, gps_plan=self._route)

    def sensors(self):
        return camera_sensor_specs(self._loop.camera_profile)+self._loop.navigation.sensor_specs()

    def run_step(self, input_data, timestamp):
        elapsed = GameTime.get_carla_time() if hasattr(GameTime,'get_carla_time') else None
        status, (steer, throttle, brake) = self._loop.step(input_data,GameTime.get_frame(),timestamp,carla_elapsed_s=elapsed)
        self._counts[status] += 1
        return carla.VehicleControl(steer=steer, throttle=throttle, brake=brake,
                                    reverse=False, hand_brake=False, manual_gear_shift=False)

    def destroy(self):
        if self._loop is not None:
            loop, self._loop = self._loop, None
            loop.close()
            print('MV step dispositions: ' + json.dumps(dict(self._counts), sort_keys=True), flush=True)


class SensorControlLoop:
    def __init__(self, navigation, supervisor, *, startup_budget_s, frame_budget_s,
                 allow_steering, clock=monotonic, camera_profile='stock', observation_stride_ticks=1,
                 route=None, trace_file=None, worker_log=None):
        if type(observation_stride_ticks) is not int or observation_stride_ticks not in (1,10):
            raise ValueError('Observation stride must be the full tick stream or a 0.5 s sample-and-hold')
        self.navigation = navigation
        self.camera_profile=camera_profile
        self._supervisor = supervisor
        self._startup_budget = startup_budget_s
        self._frame_budget = frame_budget_s
        self._allow_steering = allow_steering
        self._clock = clock
        self._stride = observation_stride_ticks
        self._latched = None
        self._last_frame = None
        self._first_packet = True
        self._failed = False
        self._route = route
        self._trace_file = trace_file
        self._worker_log = worker_log
        self._receipt = None
        self._command_id = None

    def step(self, input_data, frame, game_time_s, *, carla_elapsed_s=None):
        if self._failed:
            raise RuntimeError('The SENSORS episode has ended')
        self._receipt = None
        started_s = self._clock()
        try:
            status, control = self._step(input_data, frame, game_time_s)
        except Exception as exc:
            # There is no timeline-reset message on the wire. Abort, rather than pair
            # frames across an omission or use the prior command.
            self._failed = True
            self._latched = None
            if self._trace_file is not None:
                self._write_trace(frame,game_time_s,carla_elapsed_s,started_s,'callback_error',None,type(exc).__name__)
            raise
        if self._trace_file is not None:
            self._write_trace(frame,game_time_s,carla_elapsed_s,started_s,status,control)
        return status, control

    def _step(self, input_data, frame, game_time_s):
        opened = self._clock()
        if (isinstance(frame, bool) or not isinstance(frame, Integral)
                or (self._last_frame is not None and frame != self._last_frame + 1)):
            raise ValueError('Expected consecutive official GameTime frames')
        if type(input_data) is not dict or set(input_data) != _ALL_IDS:
            raise ValueError('Incomplete or unexpected SENSORS roster')
        for item in input_data.values():
            if (type(item) is not tuple or len(item) != 2 or isinstance(item[0], bool)
                    or not isinstance(item[0], Integral) or item[0] != frame):
                raise ValueError('Mixed or stale SENSORS frame')

        camera_data = {key: input_data[key] for key in CAMERA_NAMES}
        nav_data = {key: input_data[key] for key in NAV_IDS}
        sample = self.navigation.update(nav_data, frame=frame, game_time_s=game_time_s)
        first_frame = self._last_frame is None
        self._last_frame = frame
        if sample.fix is None:
            if first_frame and sample.reason == 'warming_up':
                validate_camera_frame(camera_data,frame=frame)
                self._observe(camera_data,nav_data,None,None)
                return 'nav_warmup', _STOP
            if sample.reason in ('rollback_protective', 'motion_protective'):
                self._latched = None
                validate_camera_frame(camera_data,frame=frame)
                self._observe(camera_data,nav_data,None,None)
                if self._receipt is not None:
                    self._receipt['navigation_reason'] = sample.reason
                    self._receipt['navigation_inputs'] = _navigation_diagnostics(nav_data)
                return sample.reason, _STOP
            if self._trace_file is not None:
                self._receipt = {'navigation_reason':sample.reason,
                                 'navigation_inputs':_navigation_diagnostics(nav_data)}
            raise RuntimeError('Navigation refused frame: ' + sample.reason)

        intent = self._route.preview(sample.fix, self.navigation.local_waypoint) if self._route is not None else None
        if self._latched is not None and frame < self._latched[0]:
            # This is the remainder of an issued actuation, not a transfer of an
            # old plan to a new frame. No lease is renewed by a held physics tick.
            validate_camera_frame(camera_data,frame=frame)
            self._observe(camera_data,nav_data,sample.fix,intent)
            return self._latched[1], self._latched[2]

        self._latched = None
        packet = pack_sensors(camera_data, session=sample.stamp.session, frame=frame,
                              game_time_s=game_time_s, navigation=sample.fix, route_intent=intent)
        self._observe(camera_data,nav_data,sample.fix,intent,packet.sha256)
        deadline = opened + (self._startup_budget if self._first_packet else self._frame_budget)
        self._first_packet = False
        reply = self._supervisor.exchange(packet, deadline_s=deadline)
        if self._supervisor.retired_reason is not None:
            if self._receipt is not None:
                self._receipt['transport_status'] = self._supervisor.retired_reason
            raise RuntimeError('Frame transport retired: ' + self._supervisor.retired_reason)
        reply = resolve_reply(packet.stamp, packet.sha256, reply, received_s=self._clock(),
                              deadline_s=deadline, allow_steering=self._allow_steering)
        if reply.status in _BINDING_FAILURES:
            if self._receipt is not None:
                self._receipt['transport_status'] = reply.status
            raise RuntimeError('Frame control refused: ' + reply.status)
        if self._stride>1:
            held_status = 'held_candidate' if reply.status=='candidate' else 'held_brake'
            self._latched = (frame+self._stride,held_status,reply.control)
        return reply.status, reply.control

    def _observe(self, camera, nav, fix, intent, wire_sha=None):
        if self._trace_file is None:
            return
        raw_fix = [list(nav[GPS][1]), list(nav[IMU][1]), float(nav[SPEED][1]['speed'])]
        pose = None if fix is None else list(fix.pose_xyz_rpy_ue)
        motion = None if fix is None else list(fix.motion_ue)
        route = None if intent is None else [intent.forward_m,intent.left_m,intent.remaining_m,intent.approach_speed_mps]
        pixels = {key: sha256(memoryview(camera[key][1])).hexdigest() for key in CAMERA_NAMES}
        payload = [pixels, raw_fix, pose, motion, route]
        digest = sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self._receipt = {'observation_sha256':digest, 'camera_sha256':pixels, 'wire_sha256':wire_sha,
                         'sensor_count':len(_ALL_IDS), 'pose_xyz_rpy_ue':pose, 'motion_ue':motion, 'route_intent':route}

    def _write_trace(self, frame, game_time_s, carla_elapsed_s, start, status, control, error=None):
        command = {'kind':'none','id':None,'values':None,'applied_ns':None}
        if control is not None:
            steer, throttle, brake = control
            held = status in ('held_candidate', 'held_brake')
            if not held:
                self._command_id = str(int(frame))
            command.update(kind='new_plan' if status == 'candidate' else 'held' if held else 'protective',
                           id=self._command_id,values=[throttle,brake,steer])
        row = dict(frame_id=int(frame),sim_time_s=float(game_time_s),carla_elapsed_s=carla_elapsed_s,callback_start_ns=round(start*1e9),
                   callback_return_ns=round(self._clock()*1e9),observation_sha256=None,
                   status=status,command=command,error_type=error)
        row.update(self._receipt or {})
        self._trace_file.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        self._trace_file.flush()

    def close(self):
        self._failed = True
        self._latched = None
        try:
            self._supervisor.close()
        finally:
            for handle in (self._trace_file, self._worker_log):
                if handle is not None:
                    handle.close()


def _navigation_diagnostics(nav_data):
    def finite(value):
        return float(value) if _finite_real(value) else None

    def vector(value, width):
        try:
            return [finite(value[i]) for i in range(width)] if len(value) == width else None
        except (TypeError, IndexError, KeyError):
            return None

    gps, imu, speed = (nav_data[key][1] for key in (GPS, IMU, SPEED))
    return {'gps':vector(gps,3), 'imu':vector(imu,7),
            'signed_speed_mps':finite(speed.get('speed')) if type(speed) is dict else None}


def _load_loop(config_path, session, gps_plan=None):
    path = Path(config_path)
    if not path.is_absolute():
        raise ValueError('Pass the absolute local --agent-config path')
    with path.open(encoding='utf-8') as config_file:
        config = json.load(config_file)
    if type(config) is not dict or not _CONFIG_KEYS <= set(config) <= _CONFIG_KEYS | _OPTIONAL_KEYS:
        raise ValueError('Expected the complete MV agent launch profile')
    if config['pinhole_verified'] is not True:
        raise ValueError('Optics must be confirmed before selecting this adapter')
    axle = config['rear_axle_in_actor_ue_m']
    navigation = PlanarNavFixProducer(session=session, rear_axle_in_actor_ue_m=axle,
                                      planar_verified=config['planar_verified'],
                                      filter_ax='longitudinal_calibration' in config,
                                      protect_rollback=config.get('study_mode') is not None)
    project = Path(config['project_root'])
    worker = project / 'scripts' / 'bench2drive' / 'carla_live_worker.py'
    if not project.is_absolute() or not worker.is_file():
        raise ValueError('Pass an absolute repository path with the frame worker')
    command, search_path = _worker_command(config,project,worker)
    startup, frame, slow = (_budget(config[key], limit) for key, limit in
                            (('startup_budget_s', 300.), ('frame_budget_s', 30.), ('slow_budget_s', 30.)))
    if startup < frame:
        raise ValueError('Startup budget must cover at least one steady-state frame budget')
    steering = config['steering_calibration']
    if steering is not None and (type(steering) is not list or len(steering) != 4
                                 or not all(_finite_real(item) for item in steering)):
        raise ValueError('Pass a measured four-value steering profile or null')
    args = [*command, '--session', session, '--rear-axle-in-actor-ue-m', *map(str, axle),
            '--pinhole-verified', '--reply-budget-s', str(frame), '--slow-budget-s', str(slow)]
    if steering is not None:
        args.extend(('--steering-calibration', *map(str, steering)))
    if 'steering_max_command' in config:
        max_command = config['steering_max_command']
        if steering is None or not _finite_real(max_command) or not 0. < max_command <= 1.:
            raise ValueError('A bounded steering command requires a measured steering profile')
        args.extend(('--steering-max-command', str(max_command)))
    if 'longitudinal_calibration' in config:
        measured = config['longitudinal_calibration']
        if type(measured) is not dict or set(measured) != LONGITUDINAL_PROFILE_FIELDS:
            raise ValueError('Expected a bounded longitudinal feedback profile')
        args.extend(('--longitudinal-calibration', json.dumps(measured, separators=(',',':'), allow_nan=False)))
    same_frame_wait = config.get('same_frame_wait_s', 0.)
    sync = config.get('synchronous_wait_verified', False)
    study = config.get('study_mode')
    if 'occlusion_threshold' in config:
        threshold = config['occlusion_threshold']
        if study is None or threshold not in (.25, .35):
            raise ValueError('Expected a prespecified study threshold')
        args.extend(('--study-threshold', str(threshold)))
    wait_limit = MAX_STUDY_WAIT_S if study in ('A', 'B', 'C', 'D') else 8.
    if (type(sync) is not bool or not _finite_real(same_frame_wait)
            or not 0. <= same_frame_wait <= min(wait_limit, frame, slow) or (same_frame_wait and not sync)
            or (study in ('C', 'D') and not same_frame_wait)):
        raise ValueError('Waiting for current Slow requires a verified synchronous tick and bounded wall time')
    stride = config.get('observation_stride_ticks',1)
    if type(stride) is not int or stride not in (1,10) or (stride==10 and not sync):
        raise ValueError('Sample-and-hold requires an explicitly verified synchronous simulator')
    mode = config.get('slow_mode', 'timed')
    if mode not in ('fast','timed','forward','forward-zone') or (mode!='timed' and same_frame_wait):
        raise ValueError('Only an explicit timed mode may use a same-frame wait')
    if mode in ('forward','forward-zone') and (frame>1. or slow>6.):
        raise ValueError('Forward mode needs a bounded frame deadline (up to 1s) and forecast age (up to 6s)')
    camera_profile=config.get('camera_profile','stock')
    if camera_profile in OVERLAP_LAB_PROFILES:
        raise ValueError('Reframed optics are not qualified for the official evaluator')
    restart=config.get('stereo_restart',False)
    if camera_profile not in CAMERA_PROFILES or type(restart) is not bool or (restart and not same_frame_wait):
        raise ValueError('Stereo restart requires an explicit camera profile and synchronous wait')
    effort_guard = config.get('limit_slow_forward_effort',False)
    if type(effort_guard) is not bool or (effort_guard and
            (mode!='timed' or not same_frame_wait or steering is not None or restart or stride!=10)):
        raise ValueError('Effort guard requires the straight 0.5 s sampled current-frame diagnostic')
    route = None
    if study is not None:
        if (study not in ('A','B','C','D') or mode!='timed' or camera_profile!='stock' or stride!=1
                or restart or effort_guard or steering is None or 'worker_launch' not in config
                or not {'steering_max_command','longitudinal_calibration'} <= config.keys()):
            raise ValueError('Study uses the pinned launcher, stock optics, both control profiles and full ticks')
        route = GpsRoutePlan(gps_plan, max_pace_mps=calibrated_route_pace(steering[-1]))
        seed = os.environ.get('MV_STUDY_EPISODE_SEED', '')
        if fullmatch(r'[0-9]{1,10}', seed) is None or int(seed) >= 2**32:
            raise ValueError('Study requires an explicit episode seed')
        args.extend(('--study-mode',study,'--study-seed',seed,'--clear-history-on-gap'))
    args.extend(('--slow-mode',mode,'--camera-profile',camera_profile))
    if effort_guard:
        args.append('--limit-slow-forward-effort')
    if restart:
        args.append('--stereo-restart')
    if same_frame_wait:
        args.extend(('--same-frame-wait-s', str(same_frame_wait), '--paused-simulator'))
    if 'worker_launch' in config:
        env = {'PATH':'/usr/bin:/bin:/usr/sbin:/sbin','LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1'}
    else:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, search_path)), PYTHONDONTWRITEBYTECODE='1')
    trace_file = worker_log = None
    try:
        if study is not None:
            trace_path = Path(os.environ.get('MV_STUDY_TRACE', ''))
            if not trace_path.is_absolute() or trace_path.name != 'trace.jsonl':
                raise ValueError('Study requires the absolute attempt trace.jsonl path')
            trace_file = trace_path.open('x', encoding='utf-8')
            worker_log = trace_path.with_name('worker.log').open('xb')
            args.append('--trace-frames')
        supervisor = FrameSupervisor(args, allow_steering=steering is not None, cwd=str(project), env=env,
                                     stderr_file=worker_log)
    except BaseException:
        for handle in (trace_file, worker_log):
            if handle is not None:
                handle.close()
        raise
    return SensorControlLoop(navigation, supervisor, startup_budget_s=startup,
                             frame_budget_s=frame, allow_steering=steering is not None,camera_profile=camera_profile,
                             observation_stride_ticks=stride,route=route,trace_file=trace_file,worker_log=worker_log)


def _worker_command(config,project,worker):
    search_path = (project / 'src', worker.parent)
    if 'worker_launch' in config:
        launch = config['worker_launch']
        if (_DIRECT_WORKER_KEYS.intersection(config) or type(launch) is not dict
                or set(launch)!={'launcher','manifest'} or any(type(v) is not str for v in launch.values())):
            raise ValueError('Choose exactly one trusted launcher/manifest, not an additional direct worker factory')
        executable, manifest = (Path(launch[k]) for k in ('launcher','manifest'))
        if not (executable.is_absolute() and executable.is_file() and os.access(str(executable),os.X_OK)
                and manifest.is_absolute() and manifest.is_file()):
            raise ValueError('Pass absolute paths for the executable launcher and manifest')
        return [str(executable),'--worker','--manifest',str(manifest)],search_path

    if not {'worker_python','factory'} <= config.keys():
        raise ValueError('Expected the direct worker Python and factory, or a trusted native launcher')
    python = Path(config['worker_python'])
    if not python.is_absolute() or not python.is_file() or not os.access(str(python),os.X_OK):
        raise ValueError('Pass the absolute path to the executable worker Python')
    factory = config['factory']
    if (type(factory) is not str or len(factory)>256
            or not fullmatch(r'[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*',factory,flags=ASCII)):
        raise ValueError('Pass a trusted local module:factory')
    if 'factory_import_root' in config:
        factory_root = Path(config['factory_import_root'])
        if not factory_root.is_absolute() or not factory_root.is_dir():
            raise ValueError('The trusted factory import root must be an absolute local directory')
        search_path += (factory_root,)
    return [str(python),'-B','-u',str(worker),'--factory',factory],search_path


def _finite_real(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _budget(value, maximum):
    if not _finite_real(value) or not 0. < value <= maximum:
        raise ValueError('Expected a positive bounded wall-time budget')
    return float(value)
