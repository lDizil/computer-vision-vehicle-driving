"""Bench2Drive 0.0.4 SENSORS adapter; evaluator side, Python 3.7."""

from collections import Counter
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
from carla_navfix import PlanarNavFixProducer, SENSOR_IDS as NAV_IDS
from carla_wire import CAMERA_NAMES, CAMERA_PROFILES, OVERLAP_LAB_PROFILES, camera_sensor_specs, pack_sensors, resolve_reply


_ALL_IDS = frozenset(CAMERA_NAMES) | NAV_IDS
_STOP = (0., 0., 1.)
_BINDING_FAILURES = frozenset(('stale_frame', 'invalid_timing', 'deadline_expired'))
_CONFIG_KEYS = frozenset((
    'project_root', 'worker_python', 'factory',
    'rear_axle_in_actor_ue_m', 'planar_verified', 'pinhole_verified', 'steering_calibration',
    'startup_budget_s', 'frame_budget_s', 'slow_budget_s',
))
_OPTIONAL_KEYS = frozenset(('factory_import_root', 'same_frame_wait_s', 'synchronous_wait_verified', 'slow_mode', 'camera_profile', 'stereo_restart'))


def get_entry_point():
    return 'MVBench2DriveAgent'


class MVBench2DriveAgent(AutonomousAgent):
    def __init__(self, carla_host, carla_port, debug=False):
        self._loop = None
        self._counts = Counter()
        super().__init__(carla_host, carla_port, debug)
        self.track = Track.SENSORS

    def get_hero(self):
        # Upstream __init__ calls this hook. The SENSORS agent does not read actors.
        return None

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # This smoke adapter does not implement route-conditioned planning.
        return None

    def setup(self, path_to_conf_file):
        if self._loop is not None:
            raise RuntimeError('One setup per Bench2Drive agent instance')
        # 0.0.4 appends "+save_name" to --agent-config, repeatedly across routes.
        self._loop = _load_loop(path_to_conf_file.partition('+')[0], uuid4().hex)

    def sensors(self):
        return camera_sensor_specs(self._loop.camera_profile)+self._loop.navigation.sensor_specs()

    def run_step(self, input_data, timestamp):
        status, (steer, throttle, brake) = self._loop.step(input_data, GameTime.get_frame(), timestamp)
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
                 allow_steering, clock=monotonic, camera_profile='stock'):
        self.navigation = navigation
        self.camera_profile=camera_profile
        self._supervisor = supervisor
        self._startup_budget = startup_budget_s
        self._frame_budget = frame_budget_s
        self._allow_steering = allow_steering
        self._clock = clock
        self._last_frame = None
        self._first_packet = True
        self._failed = False

    def step(self, input_data, frame, game_time_s):
        if self._failed:
            raise RuntimeError('The SENSORS episode has ended')
        try:
            return self._step(input_data, frame, game_time_s)
        except Exception:
            # There is no timeline-reset message on the wire. Abort, rather than pair
            # frames across an omission or use the prior command.
            self._failed = True
            raise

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

        nav_data = {key: input_data[key] for key in NAV_IDS}
        sample = self.navigation.update(nav_data, frame=frame, game_time_s=game_time_s)
        first_frame = self._last_frame is None
        self._last_frame = frame
        if sample.fix is None:
            if first_frame and sample.reason == 'warming_up':
                return 'nav_warmup', _STOP
            raise RuntimeError('Navigation refused frame: ' + sample.reason)

        packet = pack_sensors({key: input_data[key] for key in CAMERA_NAMES},
                              session=sample.stamp.session, frame=frame,
                              game_time_s=game_time_s, navigation=sample.fix)
        deadline = opened + (self._startup_budget if self._first_packet else self._frame_budget)
        self._first_packet = False
        reply = self._supervisor.exchange(packet, deadline_s=deadline)
        if self._supervisor.retired_reason is not None:
            raise RuntimeError('Frame transport retired: ' + self._supervisor.retired_reason)
        reply = resolve_reply(packet.stamp, packet.sha256, reply, received_s=self._clock(),
                              deadline_s=deadline, allow_steering=self._allow_steering)
        if reply.status in _BINDING_FAILURES:
            raise RuntimeError('Frame control refused: ' + reply.status)
        return reply.status, reply.control

    def close(self):
        self._failed = True
        self._supervisor.close()


def _load_loop(config_path, session):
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
                                      planar_verified=config['planar_verified'])
    project = Path(config['project_root'])
    worker = project / 'scripts' / 'bench2drive' / 'carla_live_worker.py'
    python = Path(config['worker_python'])
    if not (project.is_absolute() and worker.is_file() and python.is_absolute()
            and python.is_file() and os.access(str(python), os.X_OK)):
        raise ValueError('Pass absolute paths for the repository and executable worker Python')
    factory = config['factory']
    if (type(factory) is not str or len(factory) > 256
            or not fullmatch(r'[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', factory, flags=ASCII)):
        raise ValueError('Pass a trusted local module:factory')
    startup, frame, slow = (_budget(config[key], limit) for key, limit in
                            (('startup_budget_s', 300.), ('frame_budget_s', 30.), ('slow_budget_s', 30.)))
    if startup < frame:
        raise ValueError('Startup budget must cover at least one steady-state frame budget')
    steering = config['steering_calibration']
    if steering is not None and (type(steering) is not list or len(steering) != 4
                                 or not all(_finite_real(item) for item in steering)):
        raise ValueError('Pass a measured four-value steering profile or null')
    args = [str(python), '-B', '-u', str(worker), '--factory', factory,
            '--session', session, '--rear-axle-in-actor-ue-m', *map(str, axle),
            '--pinhole-verified', '--reply-budget-s', str(frame), '--slow-budget-s', str(slow)]
    if steering is not None:
        args.extend(('--steering-calibration', *map(str, steering)))
    same_frame_wait = config.get('same_frame_wait_s', 0.)
    sync = config.get('synchronous_wait_verified', False)
    if (type(sync) is not bool or not _finite_real(same_frame_wait)
            or not 0. <= same_frame_wait <= min(8., frame, slow) or (same_frame_wait and not sync)):
        raise ValueError('Waiting for current Slow requires a verified synchronous tick and bounded wall time')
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
    args.extend(('--slow-mode',mode,'--camera-profile',camera_profile))
    if restart:
        args.append('--stereo-restart')
    if same_frame_wait:
        args.extend(('--same-frame-wait-s', str(same_frame_wait), '--paused-simulator'))
    search_path = (project / 'src', worker.parent)
    if 'factory_import_root' in config:
        factory_root = Path(config['factory_import_root'])
        if not factory_root.is_absolute() or not factory_root.is_dir():
            raise ValueError('The trusted factory import root must be an absolute local directory')
        search_path += (factory_root,)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, search_path)), PYTHONDONTWRITEBYTECODE='1')
    supervisor = FrameSupervisor(args, allow_steering=steering is not None, cwd=str(project), env=env)
    return SensorControlLoop(navigation, supervisor, startup_budget_s=startup,
                             frame_budget_s=frame, allow_steering=steering is not None,camera_profile=camera_profile)


def _finite_real(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _budget(value, maximum):
    if not _finite_real(value) or not 0. < value <= maximum:
        raise ValueError('Expected a positive bounded wall-time budget')
    return float(value)
