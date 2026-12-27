"""Audit route 3255 after the official evaluator exits; never read the live world.

Run with the smoke run directory containing manifest.json, for instance:
    PYTHONPATH=src:scripts/bench2drive python -m study.physics_receipt /results/smoke \
        --output /results/official-smoke.json

An incomplete receipt is useful diagnostics, but does not qualify Dev10.
Calibration is a separately measured input pinned by the manifest: this tool
does not infer optical or steering calibration from position or camera hashes.
"""

import argparse
from bisect import bisect_left
from dataclasses import dataclass
from io import BytesIO
import json
from math import dist, isclose, isfinite
from pathlib import Path
from struct import Struct, pack, unpack

from carla_wire import CAMERA_NAMES
from .diagnostics_io import file_sha256, read_json, read_rows, sha256, write_json
from .matrix import _validate_actuator_profile, _validate_calibration_binding
from .route_attempts import Route, load_episode


# CARLA tag 0.9.15, CarlaRecorder{Info,Frames,EventAdd,EventDel,Position,
# AnimVehicle,VisualTime}: little-endian official Linux amd64 recorder, version 1.
# https://github.com/carla-simulator/carla/tree/0.9.15/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Recorder
_HEADER = Struct('<BI')
_START = Struct('<Qdd')
_POSITION = Struct('<I6f')
_CONTROL = Struct('<I3fBi')
_U16 = Struct('<H')
_U32 = Struct('<I')
_F64 = Struct('<d')
_REQUIRED = {6, 8, 20}
_RECORD_LIMIT = 512 * 1024 * 1024
_PACKET_LIMIT = 16 * 1024 * 1024
_MAX_FRAMES = 10_000
_CLOCK_S = .000001  # Both clocks are doubles over the same stock CARLA elapsed sequence.
_DT = .05
_MIN_DISPLACEMENT_M = .001
_MIN_RGB_CHANGED = 1
_RECORDER_NAME = 'RouteScenario_3255_rep0.log'
_BLACK_FRAME_SHA256 = {
    # 1600 × 900 BGRA, transparent and opaque black respectively.
    'c0e5fc1ce8c727d3e75fa229cdb40a4f971cf6a8dea9ba552ec8f3d3b81d8082',
    '28e81ae3b6125e9e9e647ab2a442e41d91ca0436a3de6e8fe342a117f2eb3ec2',
}
_SMOKE = Route('3255', 'Town13', ('ParkingCrossingPedestrian',), True, True)
_HERO_BLUEPRINT = 'vehicle.lincoln.mkz_2020'
_WEIGHT_PATHS = {
    'fast_head': 'cache/fast-metric-stage2-v1/trial/heads/fit/vision.safetensors',
    'road_head': 'cache/fast-ground-road-v1/trial/fit/fits/ground_history.safetensors',
    'bridge': 'cache/paired-slow-v1/fit/results/bridge-projector.safetensors',
}


@dataclass(frozen=True)
class RecordedTick:
    local_id: int
    elapsed_s: float
    xyz_m: tuple | None
    rpy_deg: tuple | None
    control: tuple | None


def read_recorder(path):
    if path.stat().st_size > _RECORD_LIMIT:
        raise ValueError('recorder exceeds the supported smoke size')
    with path.open('rb') as stream:
        version, = _U16.unpack(_take(stream, 2))
        if version != 1 or _string(stream) != 'CARLA_RECORDER':
            raise ValueError('not a CARLA recorder v1 file')
        _take(stream, 8)  # Linux amd64 time_t in the CARLA 0.9.15 recorder header.
        town = _string(stream).split('/')[-1]
        if town != _SMOKE.town:
            raise ValueError('recorder map does not match the official smoke route')
        return _parse_frames(stream)


def _parse_frames(stream):
    ticks = []
    hero = None
    last_relative = None
    state = None
    while raw := stream.read(_HEADER.size):
        if len(raw) != _HEADER.size:
            raise ValueError('truncated recorder packet header')
        kind, size = _HEADER.unpack(raw)
        if size > _PACKET_LIMIT or kind > 22:
            raise ValueError('unsupported recorder packet ID or size')
        raw = _take(stream, size)
        if kind == 0:
            if state is not None or size != _START.size or len(ticks) >= _MAX_FRAMES:
                raise ValueError('invalid recorder frame start')
            local, duration, relative = _START.unpack(raw)
            if (local != len(ticks) + 1 or not all(isfinite(x) for x in (relative, duration))
                    or (last_relative is None and relative != 0.)
                    or (last_relative is not None and not _near(relative - last_relative, _DT))
                    or (duration != -1. and not _near(duration, _DT))):
                raise ValueError('recorder frame counters or relative clock do not match the stock 20 Hz run')
            state = (local, duration, relative, {})
        elif state is None:
            raise ValueError('recorder packet outside of a complete frame')
        elif kind == 1:
            local, duration, relative, packets = state
            if size or not _REQUIRED <= packets.keys() or (ticks and ticks[-1][1] == -1.):
                raise ValueError('invalid recorder frame end or missing state/control/clock')
            additions = _hero_additions(packets[2]) if 2 in packets else []
            if len(additions) > 1 or (additions and hero is not None):
                raise ValueError('multiple declarations of a hero actor')
            if additions:
                hero, = additions
            if 3 in packets and hero in _deleted_actor_ids(packets[3]):
                raise ValueError('hero was deleted before recording ended')
            if hero is None:
                raise ValueError('recording does not declare a unique Lincoln MKZ with role_name=hero')
            visual, = _F64.unpack(packets[20])
            if not isfinite(visual) or visual < 0 or (ticks and not _near(visual - ticks[-1][0].elapsed_s, _DT)):
                raise ValueError('recorder VisualTime is not a continuous stock 20 Hz clock')
            pose = _actor_record(packets[6], _POSITION, hero)
            xyz = tuple(n / 100. for n in pose[:3]) if pose else None  # UE native cm -> m.
            rpy = pose[3:] if pose else None
            signature = _actor_record(packets[8], _CONTROL, hero)
            control = None
            if signature:
                steer, throttle, brake, hand_brake, _gear = signature
                control = _vehicle_control([throttle, brake, steer])
                if hand_brake not in (0, 1):
                    raise ValueError('invalid CARLA hand-brake value')
                control = (*control, bool(hand_brake))
            ticks.append((RecordedTick(local, visual, xyz, rpy, control), duration))
            last_relative, state = relative, None
        else:
            if kind in state[3]:
                raise ValueError('duplicate recorder packet in a frame')
            state[3][kind] = raw if kind in _REQUIRED or kind in (2, 3) else None
            if kind == 20 and size != _F64.size:
                raise ValueError('invalid recorder VisualTime')
    if state is not None or not ticks or hero is None or ticks[-1][1] != -1.:
        raise ValueError('incomplete CARLA recorder framing')
    return hero, [tick for tick, _ in ticks]


def _take(stream, n):
    raw = stream.read(n)
    if len(raw) != n:
        raise ValueError('truncated recorder packet or string')
    return raw


def _string(stream):
    size, = _U16.unpack(_take(stream, _U16.size))
    if size > 4096:
        raise ValueError('unbounded recorder string')
    return _take(stream, size).decode('utf-8')


def _hero_additions(raw):
    stream = BytesIO(raw)
    count, = _U16.unpack(_take(stream, 2))
    hero = []
    actor_ids = set()
    for _ in range(count):
        actor_id, = _U32.unpack(_take(stream, 4))
        actor_kind = _take(stream, 1)[0]
        if actor_id == 0 or actor_id in actor_ids:
            raise ValueError('invalid or duplicate actor create event')
        actor_ids.add(actor_id)
        _take(stream, 6 * 4 + 4)  # Location, Euler rotation, blueprint UId.
        blueprint = _string(stream)
        attribute_count, = _U16.unpack(_take(stream, 2))
        attrs = {}
        for _ in range(attribute_count):
            _take(stream, 1)  # Attribute type (not needed for role_name).
            key, value = _string(stream), _string(stream)
            if key in attrs:
                raise ValueError('duplicate actor attribute')
            attrs[key] = value
        if attrs.get('role_name') == 'hero':
            if blueprint != _HERO_BLUEPRINT or actor_kind != 1:
                raise ValueError('hero is not the stock evaluator Lincoln MKZ vehicle')
            hero.append(actor_id)
    if stream.read(1):
        raise ValueError('unexpected padding in recorder actor create packet')
    return hero


def _deleted_actor_ids(raw):
    count, = _U16.unpack(raw[:2]) if len(raw) >= 2 else (-1,)
    if count < 0 or len(raw) != 2 + count * _U32.size:
        raise ValueError('invalid recorder actor deletion packet')
    return {actor for actor, in _U32.iter_unpack(raw[2:])}


def _actor_record(raw, record, hero):
    count, = _U16.unpack(raw[:2]) if len(raw) >= 2 else (-1,)
    if count < 0 or len(raw) != 2 + count * record.size:
        raise ValueError('invalid recorder control/position packet size')
    values = [values[1:] for values in record.iter_unpack(raw[2:]) if values[0] == hero]
    if len(values) > 1 or values and not all(isfinite(v) for v in values[0]):
        raise ValueError('ambiguous or nonfinite hero state in recorder frame')
    return values[0] if values else None


def _vehicle_control(values):
    if (not isinstance(values, list) or len(values) != 3 or not all(_number(v) for v in values)
            or not (0 <= values[0] <= 1 and 0 <= values[1] <= 1 and -1 <= values[2] <= 1)):
        raise ValueError('invalid CARLA control triplet')
    return unpack('<3f', pack('<3f', *values))


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _near(a, b):
    return isclose(a, b, rel_tol=0., abs_tol=_CLOCK_S)


def _receipt(path):
    path = path.resolve(strict=True)
    return {'path': str(path), 'sha256': file_sha256(path)}


def _worker(path):
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('oversized smoke worker log')
    frames, loaded, launcher, seeds = {}, [], [], []
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            prefix, _, body = line.partition(' ')
            if prefix == 'MV_FRAME_TRACE':
                row = json.loads(body)
                frame = row['frame']
                if type(frame) is not int or frame < 0 or frame in frames:
                    raise ValueError('invalid or duplicate worker frame')
                sha256(row['source_sha256'], 'worker source')
                frames[frame] = row
            elif prefix == 'MV_LOADED_MODEL':
                loaded.append(json.loads(body))
            elif prefix == 'MV_NATIVE_WORKER':
                launcher.append(json.loads(body))
            elif prefix == 'MV_STUDY_SEED':
                seeds.append(body.strip())
    return frames, loaded, launcher, seeds


def _verify_load(loaded, launcher, seeds, qualification):
    pin = qualification['files']['model_manifest']['sha256']
    if (len(loaded) != 1 or len(launcher) != 1 or seeds != ['0']
            or launcher[0].get('manifest_sha256') != pin
            or launcher[0].get('host_profile') != 'explicit_linux_candidate'):
        return False
    attestation, = loaded
    runtime = attestation.get('runtime', {})
    if (attestation.get('status') != 'worker_factory_loaded' or attestation.get('launch_manifest_sha256') != pin
            or runtime.get('system') != 'Linux' or runtime.get('machine') not in ('x86_64', 'amd64')):
        return False
    sources = attestation.get('verified_model_assets', {})
    backbones = attestation.get('verified_alignment_backbones', {})
    hashes = {role: sources.get(path) for role, path in _WEIGHT_PATHS.items()}
    hashes.update({
        'fast_backbone': backbones.get('vision', {}).get('files', {}).get('model.safetensors', {}).get('sha256'),
        'slow_model': backbones.get('language', {}).get('files', {}).get('model.safetensors', {}).get('sha256'),
        'independent_detector': attestation.get('verified_sparse4d', {}).get('checkpoint_sha256'),
    })
    return all(isinstance(digest, str) and sha256(digest, role) == qualification['weights'][role]['sha256']
               for role, digest in hashes.items())


def _callback_trace(path, ticks, workers, mode):
    # CARLA OnPostTick emits recorder VisualTime before world snapshots and the
    # render. Upstream ScenarioManager returns control *after* reading tick n;
    # its result is observable in the server's control and pose at n+1.
    clock = [tick.elapsed_s for tick in ticks]
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('oversized smoke callback trace')
    rows = list(read_rows(path))
    if not rows or len(rows) > _MAX_FRAMES:
        raise ValueError('missing or oversized smoke callback trace')
    full, longest = 0, 0
    joined = 0
    matches, mismatch, no_control, outside, unbound = 0, 0, 0, 0, 0
    witnesses = []
    previous_frame = previous_sim_s = previous_row = previous_tick = previous_worker = None
    for row in rows:
        frame, elapsed, sim = row['frame_id'], row.get('carla_elapsed_s'), row['sim_time_s']
        if (type(frame) is not int or frame < 0 or not _number(elapsed) or not _number(sim) or elapsed < 0 or sim < 0
                or previous_frame is not None and (frame != previous_frame + 1 or not _near(sim - previous_sim_s, _DT))):
            raise ValueError('callback missing absolute CARLA time or consecutive 20 Hz frame stamps')
        center = bisect_left(clock, elapsed)
        possibilities = [i for i in (center - 1, center) if 0 <= i < len(ticks) and _near(clock[i], elapsed)]
        tick = ticks[possibilities[0]] if len(possibilities) == 1 else None
        if tick is None:
            outside += 1
        elif previous_tick is not None and tick.local_id != previous_tick.local_id + 1:
            raise ValueError('callback/recorder frame mapping is not one-to-one')
        if _full_packet(row):
            full += 1
            longest = max(longest, full)
        else:
            full = 0
        worker = workers.get(frame)
        wire = row.get('wire_sha256')
        if wire is not None:
            sha256(wire, 'callback wire')
        if (wire is not None and worker is not None and worker['source_sha256'] == wire
                and worker.get('study_mode') == mode and type(worker.get('sim_us')) is int
                and worker['sim_us'] == round(sim * 1_000_000)):
            joined += 1
        elif wire is not None:
            unbound += 1
            worker = None
        else:
            worker = None
        if previous_row is not None and previous_tick is not None and tick is not None:
            command = previous_row['command']
            if command['kind'] not in ('new_plan', 'protective', 'held', 'none'):
                raise ValueError('invalid callback command kind')
            if command['kind'] == 'none' or tick.control is None:
                no_control += 1
            elif (_vehicle_control(command['values']) + (False,)) != tick.control:
                mismatch += 1
            elif command['kind'] == 'new_plan' and command.get('id') == str(previous_frame):
                matches += 1
                evidence = _feedback(previous_row, row, previous_tick, tick, previous_worker, worker)
                if evidence is not None and len(witnesses) < 12:
                    witnesses.append(evidence)
        previous_frame, previous_sim_s, previous_row, previous_tick, previous_worker = frame, sim, row, tick, worker
    return {'total_callbacks': len(rows), 'consecutive_full_sensor_packets': longest,
            'bound_worker_frames': joined, 'unbound_wire_callbacks': unbound, 'callbacks_without_recorder_frame': outside,
            'new_plan_controls_recorded_at_next_frame': matches, 'available_controls_not_matched': mismatch,
            'transitions_without_control': no_control, 'feedback_examples': witnesses,
            'last_callback_has_no_next_observation': True,
            'frame_binding_verified': longest >= 12 and joined > 0 and not (unbound or outside or mismatch or no_control)
                                      and matches > 0,
            'vehicle_state_feedback_verified': bool(witnesses), 'next_observation_feedback_verified': bool(witnesses)}


def _full_packet(row):
    images = row.get('camera_sha256', {})
    if row.get('sensor_count') != 9 or not isinstance(images, dict) or set(images) != set(CAMERA_NAMES):
        return False
    sha256(row.get('observation_sha256'), 'complete callback observation')
    return all(sha256(digest, f'{name} RGB') not in _BLACK_FRAME_SHA256 for name, digest in images.items())


def _seq(value, n):
    return isinstance(value, list) and len(value) == n and all(_number(v) for v in value)


def _feedback(a, b, start, end, worker, next_worker):
    if (not _full_packet(a) or not _full_packet(b) or worker is None or next_worker is None
            or worker.get('source_sha256') != a.get('wire_sha256') or next_worker.get('source_sha256') != b.get('wire_sha256')
            or not worker.get('fast_candidates_sha256') or not worker.get('selected_id')
            or start.xyz_m is None or end.xyz_m is None
            or not _seq(a.get('pose_xyz_rpy_ue'), 6) or not _seq(b.get('pose_xyz_rpy_ue'), 6)
            or not _seq(a.get('motion_ue'), 4) or not _seq(b.get('motion_ue'), 4)):
        return None
    sha256(worker['fast_candidates_sha256'], 'executed Fast bank')
    changed = [key for key in CAMERA_NAMES if a['camera_sha256'][key] != b['camera_sha256'][key]]
    recorder_displacement = dist(start.xyz_m, end.xyz_m)
    sensor_displacement = dist(a['pose_xyz_rpy_ue'][:3], b['pose_xyz_rpy_ue'][:3])
    if len(changed) < _MIN_RGB_CHANGED or min(recorder_displacement, sensor_displacement) < _MIN_DISPLACEMENT_M:
        return None
    before = start.control
    if before is None or before == end.control:
        return None  # Repeated identical commands are evidence of continuity, not an actuation change.
    return {'command_id': a['command']['id'], 'frame_before': a['frame_id'], 'frame_after': b['frame_id'],
            'recorder_frame_before': start.local_id, 'recorder_frame_after': end.local_id,
            'vehicle_pose_before_xyz_m': start.xyz_m, 'vehicle_pose_after_xyz_m': end.xyz_m,
            'vehicle_rpy_before_deg': start.rpy_deg, 'vehicle_rpy_after_deg': end.rpy_deg,
            'vehicle_displacement_m': recorder_displacement, 'nav_displacement_m': sensor_displacement,
            'previous_recorded_control': before, 'recorded_control': end.control, 'changed_camera_ids': changed,
            'rgb_hashes_before': a['camera_sha256'], 'rgb_hashes_after': b['camera_sha256']}


def build_receipt(run):
    run = run.resolve(strict=True)
    manifest_path = run / 'manifest.json'
    manifest = read_json(manifest_path)
    if (manifest.get('scope'), manifest.get('profile'), manifest.get('track'), manifest.get('carla_version')) != (
            'official_bench2drive', 'smoke', 'SENSORS', '0.9.15'):
        raise ValueError('readiness inspection needs a frozen official CARLA 0.9.15 smoke run')
    frozen = _receipt(manifest_path)
    if read_json(run / 'manifest-integrity.json') != {'manifest_sha256': frozen['sha256']}:
        raise ValueError('the smoke manifest no longer matches its frozen checksum')
    qualification = manifest['qualification']
    host = qualification.get('host', {})
    if qualification.get('status') != 'official_ready' or host.get('system') != 'Linux' or host.get('machine') not in ('x86_64', 'amd64'):
        raise ValueError('this smoke plan has no qualified Linux execution profile')
    if (manifest.get('seeds') != [0] or manifest.get('modes') != ['A', 'D'] or
            [(r.get('route_id'), r.get('town')) for r in manifest['routes']] != [('3255', 'Town13')]):
        raise ValueError('unexpected official smoke route, modes or seed')
    calibration = _receipt(Path(qualification['evidence']['calibration']['path']))
    if calibration != qualification['evidence']['calibration']:
        raise ValueError('the manually measured calibration artifact changed after freeze')
    records = {mode: _inspect_attempt(run, mode, qualification, calibration) for mode in ('A', 'D')}
    fields = ('frame_binding_verified', 'calibration_verified', 'weights_loaded_verified',
              'vehicle_state_feedback_verified', 'next_observation_feedback_verified')
    verified = all(all(record.get(key) is True for key in fields) and record['consecutive_full_sensor_packets'] >= 12
                   for record in records.values())
    return {'schema_version': 1, 'scope': 'official_recorder_post_run', 'status': 'verified' if verified else 'incomplete',
            'route_id': '3255', 'town': 'Town13', 'track': 'SENSORS', 'seed': 0, 'records': records,
            'manifest': frozen, 'calibration': calibration, 'model_manifest_sha256': qualification['files']['model_manifest']['sha256'],
            'limits': 'Recorded control and observed feedback at the next tick, not counterfactual causality or per-camera exposure synchronization.'}


def _inspect_attempt(run, mode, qualification, calibration):
    episode = load_episode(run, _SMOKE, 0, mode)
    if episode.outcome is None:
        return {'episode_status': episode.status, 'reason': episode.reason, 'consecutive_full_sensor_packets': 0}
    if episode.representative.trace_integrity != 'verified':
        raise ValueError(f'{mode}: terminal evaluator output lacks immutable timed frame traces')
    official = read_json(episode.representative.path / 'evaluator.json')
    sensor_icons = official.get('sensors', [])
    if sorted(sensor_icons) != sorted(('carla_camera',) * 6 + ('carla_gnss', 'carla_imu', 'carla_speedometer')):
        raise ValueError(f'{mode}: official evaluator did not report the six RGB and three navigation sensors')
    folder = episode.representative.path
    # The matrix uses the official --record path; each smoke attempt must own exactly one output.
    recordings = list((folder / 'carla-recordings').glob('*.log'))
    if (len(recordings) != 1 or not recordings[0].is_file() or recordings[0].is_symlink()
            or recordings[0].name!=_RECORDER_NAME):
        raise ValueError(f'{mode}: expected one dedicated original CARLA binary recording')
    recorder = recordings[0]
    pinned = read_json(folder / 'attempt.json')['artifact_sha256']
    recorder_ref = _receipt(recorder)
    start_ref = _receipt(folder / 'start.json')
    if (pinned.get(str(recorder.relative_to(folder))) != recorder_ref['sha256']
            or pinned.get('start.json') != start_ref['sha256']):
        raise ValueError(f'{mode}: original recorder or evaluator invocation checksum differs from the saved attempt')
    hero, ticks = read_recorder(recorder)
    trace, worker = folder / 'trace.jsonl', folder / 'worker.log'
    frames, loaded, launcher, seeds = _worker(worker)
    feedback = _callback_trace(trace, ticks, frames, mode)
    config = qualification['mode_configs'][mode]
    config_path = Path(config['path'])
    if _receipt(config_path) != config:
        raise ValueError(f'{mode}: measured agent config changed after freeze')
    declared = read_json(config_path)
    if (declared.get('study_mode') != mode or declared.get('pinhole_verified') is not True
            or declared.get('planar_verified') is not True or not declared.get('steering_calibration')
            or declared.get('observation_stride_ticks', 1) != 1):
        raise ValueError(f'{mode}: wrong mode or absent measured steering, optics or navigation profile')
    _validate_actuator_profile(declared)
    _validate_calibration_binding(declared, read_json(Path(calibration['path'])))
    _verify_start(folder / 'start.json', folder, mode, qualification, config_path)
    return {**feedback, 'calibration_verified': True, 'calibration_sha256': calibration['sha256'],
            'weights_loaded_verified': _verify_load(loaded, launcher, seeds, qualification),
            'evaluator': _receipt(folder / 'evaluator.json'), 'trace': _receipt(trace), 'worker_log': _receipt(worker),
            'recorder': recorder_ref, 'invocation': start_ref, 'hero_actor_id': hero, 'recorded_frames': len(ticks)}


def _verify_start(path, folder, mode, qualification, config_path):
    raw = read_json(path)
    if (raw.get('route_id'), raw.get('seed'), raw.get('mode')) != ('3255', 0, mode):
        raise ValueError('attempt start does not identify this smoke arm')
    command = raw['command']
    if not isinstance(command, list) or not all(isinstance(arg, str) for arg in command):
        raise ValueError('invalid evaluator invocation record')
    expected = {
        '--routes-subset': '3255', '--repetitions': '1', '--track': 'SENSORS', '--traffic-manager-seed': '0',
        '--routes': str(Path(qualification['b2d_root']) / 'leaderboard/data/drivetransformer_bench2drive_dev10.xml'),
        '--agent': qualification['files']['agent']['path'], '--agent-config': str(config_path),
        '--checkpoint': str(folder / 'evaluator.json'), '--record': str(folder / 'carla-recordings'),
    }
    if ('--resume' in command or command[:2] != [qualification['files'][key]['path'] for key in ('evaluator_python', 'evaluator')]
            or any(command.count(flag) != 1 or command[command.index(flag)+1:command.index(flag)+2] != [value]
                   for flag, value in expected.items())):
        raise ValueError('stored attempt does not invoke the pinned official smoke evaluator')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, help='write the new receipt to this file (otherwise stdout)')
    args = parser.parse_args(argv)
    try:
        report = build_receipt(args.run)
        if args.output is None:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        else:
            write_json(args.output, report)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.exit(2, f'physics receipt: {exc}\n')
    return 0 if report['status'] == 'verified' else 1


if __name__ == '__main__':
    raise SystemExit(main())
