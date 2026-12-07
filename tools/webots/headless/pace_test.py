"""Independent 20 Hz replay over the headless model socket; no vehicle is actuated."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256 as digest
import importlib.util
import json
from pathlib import Path
import platform
from subprocess import TimeoutExpired
import sys
from time import monotonic_ns, sleep
import zlib


REPO = Path(__file__).resolve().parents[3]
WIRE = REPO / 'scripts/bench2drive'
sys.path.append(str(WIRE))
from carla_frame_supervisor import FrameSupervisor
from carla_wire import CAMERA_BYTES, CAMERA_NAMES, FRAME_PERIOD_US, HEIGHT, WIDTH, FrameStamp, NavFix, RawObservation, RouteIntent

# The route runner is also called study.py; don't replace its module when
# loading sibling timing helpers in a combined test or analysis process.
PACKAGE = '_mv_headless_pace_diagnostics'
if PACKAGE not in sys.modules:
    specification = importlib.util.spec_from_loader(PACKAGE,loader=None,is_package=True)
    helpers = importlib.util.module_from_spec(specification)
    helpers.__path__ = [str(WIRE/'study')]
    sys.modules[PACKAGE] = helpers
from _mv_headless_pace_diagnostics.diagnostics_io import canonical_sha256, file_sha256, fraction, read_json, read_rows, sha256, write_json
from _mv_headless_pace_diagnostics.diagnostics_timing import summarize_timing, timing_comparison


SESSION = 'mv-webots-local-r2027a'
PERIOD_NS = FRAME_PERIOD_US * 1000
COMMIT_NS = PERIOD_NS // 2
BRIDGE = Path('/bridge')
SAMPLE_TICKS = 10
FIRST_FRAME = 20
SLOW_BUDGET_NS = 300_000_000
STOP = (0., 0., 1.)
LIMIT = 2 * 1024 * 1024
SCOPE = 'webots_headless_independent_sensor_workload'
SOURCE_TYPES = ('webots_jpeg_decoded_bgra', 'synthetic_metric_raster_bgra')


@dataclass(frozen=True)
class Sample:
    label: dict
    pose: tuple
    motion: tuple
    route: RouteIntent | None
    cameras: tuple


def _bounded(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f'Unbounded or missing local workload file: {path.name}')
    return path


def _source_samples(attempt, selected):
    from PIL import Image

    evidence = read_json(_bounded(attempt/'attempt.json', LIMIT))
    for name in ('images.jsonl', 'trace.jsonl'):
        path = _bounded(attempt/name, 12 * LIMIT)
        if evidence['artifacts'].get(name) != file_sha256(path):
            raise ValueError(f'Unverified Webots image-source ledger: {name}')
    ticks = {row['frame_id']: row for row in read_rows(attempt/'trace.jsonl')}
    groups = {}
    for row in read_rows(attempt/'images.jsonl'):
        frame, camera = row['frame_id'], row['camera']
        if camera not in CAMERA_NAMES or camera in groups.setdefault(frame, {}):
            raise ValueError('Unknown or duplicate camera in source capture')
        groups[frame][camera] = row
    ids = sorted(frame for frame, images in groups.items() if set(images) == set(CAMERA_NAMES))
    if selected and (selected != sorted(set(selected)) or not set(selected) <= set(ids)):
        raise ValueError(f'Select distinct increasing frames with six source images: {ids}')
    ids = selected or ids[:6]
    if not 2 <= len(ids) <= 6:
        raise ValueError('Workload needs two to six complete six-camera excerpts')
    for frame in ids:
        tick = ticks[frame]
        original = sha256(tick['observation_sha256'], 'source observation SHA')
        cameras = []
        for name in CAMERA_NAMES:
            image = groups[frame][name]
            relative = Path(image['path'])
            if (image.get('unannotated') is not True or image['observation_sha256'] != original
                    or image['camera_sha256'] != tick['camera_sha256'][name] or relative.is_absolute()
                    or '..' in relative.parts or relative.parts[:1] != ('images',)):
                raise ValueError('Source JPEG is not bound to the exact logged unannotated capture')
            path = _bounded(attempt/relative, LIMIT)
            if not path.resolve().is_relative_to(attempt.resolve()) or file_sha256(path) != image['sha256']:
                raise ValueError('Source JPEG changed or escaped its evidence directory')
            with Image.open(path) as rgb:
                if rgb.format != 'JPEG' or rgb.size != (WIDTH, HEIGHT):
                    raise ValueError('Expected full-size 1600 × 900 source JPEG, never upscaled thumbnails')
                cameras.append(rgb.convert('RGBA').tobytes('raw', 'BGRA'))
        label = {'source_frame_id': frame, 'source_sim_time_s': tick['sim_time_s'],
                 'source_observation_sha256': original,
                 'source_jpeg_sha256': {name: groups[frame][name]['sha256'] for name in CAMERA_NAMES}}
        yield Sample(label, tuple(tick['pose_xyz_rpy_ue']), tuple(tick['motion_ue']),
                     RouteIntent(*tick['route_intent']) if tick.get('route_intent') is not None else None, tuple(cameras))


def _synthetic_samples():
    sys.path.append(str(REPO/'src'))
    from reactive_occlusion_world import OcclusionWireWorld

    world = OcclusionWireWorld('occluded-exit',session=SESSION,approach='long')
    world._ego.speed_mps,world._ego.x_m = 5.,2.5
    first = world.observe()
    from carla_wire import ControlReply

    world.apply_reply(first,ControlReply(first.stamp,first.sha256,'candidate',(0.,0.,0.)))
    for packet in (first,world.observe()):
        label = {'source_frame_id': int(packet.stamp.frame), 'source_sim_time_s': packet.stamp.sim_us/1e6,
                 'source_observation_sha256': packet.sha256}
        yield Sample(label, packet.navigation.pose_xyz_rpy_ue, packet.navigation.motion_ue, None, packet.bgra)


def prepare(output, attempt=None, selected=None):
    kind = SOURCE_TYPES[1] if attempt is None else SOURCE_TYPES[0]
    if attempt is None and selected:
        raise ValueError('Synthetic raster corpus has fixed frames; --source-frame is for a Webots attempt')
    samples = _synthetic_samples() if attempt is None else _source_samples(attempt, selected)
    output.mkdir()
    rows = []
    for i, sample in enumerate(samples):
        _packet(i, sample)  # Validate the reused sensor and wire fields before sealing.
        files = {}
        for name, pixels in zip(CAMERA_NAMES, sample.cameras, strict=True):
            filename = f'sample-{i}-{name}.bgra.deflate'
            encoded = zlib.compress(pixels, 1)
            (output/filename).write_bytes(encoded)
            files[name] = {'path':filename, 'deflate_sha256':digest(encoded).hexdigest(),
                           'decoded_bgra_sha256':digest(pixels).hexdigest()}
        route = sample.route
        rows.append({'source_label':sample.label, 'pose_ue':sample.pose, 'motion_ue':sample.motion,
                     'route_ue':None if route is None else [route.forward_m,route.left_m,route.remaining_m,route.approach_speed_mps],
                     'cameras':files})
    header = {'schema_version':1, 'source_type':kind, 'scope':SCOPE, 'source_is_closed_loop':False,
              'encoding':'independent zlib streams of 1600x900 BGRA', 'replay_sample_hold_ticks':SAMPLE_TICKS,
              'samples':rows}
    write_json(output/'workload.json', header)
    return {'source_type':kind, 'sample_count':len(rows), 'workload_sha256':file_sha256(output/'workload.json')}


def _packet(frame, sample):
    stamp = FrameStamp(SESSION, frame, frame*FRAME_PERIOD_US)
    return RawObservation(NavFix(stamp, sample.pose, sample.motion), sample.cameras, sample.route)


def load_workload(root):
    root = root.resolve(strict=True)
    path = _bounded(root/'workload.json', LIMIT)
    header = read_json(path)
    if (header['schema_version'] != 1 or header['scope'] != SCOPE or header['source_type'] not in SOURCE_TYPES
            or header['replay_sample_hold_ticks'] != SAMPLE_TICKS or not 2 <= len(header['samples']) <= 6):
        raise ValueError('Unknown or unbounded independent replay corpus')
    samples = []
    for i, row in enumerate(header['samples']):
        pixels = []
        if set(row['cameras']) != set(CAMERA_NAMES):
            raise ValueError('Workload does not contain the pinned six-camera roster')
        for name in CAMERA_NAMES:
            ref = row['cameras'][name]
            filename = f'sample-{i}-{name}.bgra.deflate'
            if ref['path'] != filename:
                raise ValueError('Workload file escapes its canonical camera path')
            compressed = _bounded(root/filename, CAMERA_BYTES + 65536).read_bytes()
            if digest(compressed).hexdigest() != ref['deflate_sha256']:
                raise ValueError('Workload bytes differ from the frozen source excerpt')
            decoder = zlib.decompressobj()
            bgra = decoder.decompress(compressed, CAMERA_BYTES + 1)
            if (len(bgra) != CAMERA_BYTES or not decoder.eof or decoder.unused_data
                    or digest(bgra).hexdigest() != ref['decoded_bgra_sha256']):
                raise ValueError('Workload is not a bounded, single full-size camera stream')
            pixels.append(bgra)
        source = row['source_label']
        sha256(source['source_observation_sha256'], 'original observation SHA')
        if type(source['source_frame_id']) is not int or type(source['source_sim_time_s']) not in (int,float):
            raise ValueError('Workload lacks original physical frame labels')
        route = RouteIntent(*row['route_ue']) if row['route_ue'] is not None else None
        sample = Sample(source, tuple(row['pose_ue']), tuple(row['motion_ue']), route, tuple(pixels))
        _packet(i, sample)
        samples.append(sample)
    return header, file_sha256(path), tuple(samples)


def _wait(due, clock, sleeper):
    left = due-clock()
    if left > 0:
        sleeper(left/1e9)


def _exchange(supervisor, frame, sample, clock, budget_s):
    packet = _packet(frame, sample)
    opened = clock()
    reply = supervisor.exchange(packet, deadline_s=opened/1e9+budget_s)
    return packet.sha256, opened, clock(), reply


def schedule(supervisor, samples, frames, warmup, stride, mode, *, clock=monotonic_ns, sleeper=sleep,
             sample_resources=lambda: {}, lane_factory=ThreadPoolExecutor):
    raw, pending = [], None
    origin = clock() + 2 * PERIOD_NS

    def finish(pending):
        f, task = pending
        item = raw[f-FIRST_FRAME]
        try:
            wire, opened, arrived, reply = task.result()
        except (OSError, ValueError, RuntimeError) as error:
            item.update(transport_error=type(error).__name__, exchange_result='error')
            return f, None, None
        item.update(wire_sha256=wire, wire_opened_ns=opened, reply_ns=arrived, wire_status=reply.status,
                    exchange_result='candidate' if reply.status=='candidate' else 'no_candidate',
                    transport_error=supervisor.retired_reason)
        return f, arrived, reply

    main_cpu_start = None
    with lane_factory(max_workers=1, thread_name_prefix='mv-headless-pace') as lane:
        for offset in range(frames):
            frame = FIRST_FRAME + offset
            due = origin + offset * PERIOD_NS
            commit = due + COMMIT_NS
            _wait(due, clock, sleeper)
            captured = clock()
            if offset == warmup:
                main_cpu_start = sample_resources()
            index = (frame//SAMPLE_TICKS) % len(samples)
            sample = samples[index]
            row = {'frame_id':frame, 'sim_time_s':frame*FRAME_PERIOD_US/1e6, 'capture_ns':captured,
                   'nominal_capture_ns':due, 'commit_due_ns':commit, 'source_sample_index':index,
                   'source_label':sample.label, 'delivery_ns':None, 'fast_ready_ns':None, 'slow':None,
                   'transport_error':None,
                   'trigger':'disabled' if mode=='A' else 'unavailable'}
            raw.append(row)
            if pending is not None and pending[1].done():
                finish(pending)
                pending = None
            if offset % stride:
                row['dispatch'] = 'not_sampled_by_profile'
            elif supervisor.retired_reason is not None:
                row.update(dispatch='transport_retired', transport_error=supervisor.retired_reason)
            elif pending is not None:
                row['dispatch'] = 'host_transport_busy'
            elif clock() >= commit:
                row['dispatch'] = 'host_missed_submission'
            else:
                pending = (frame, lane.submit(_exchange, supervisor, frame, sample, clock, 10.))
                row['dispatch'] = 'submitted'
            _wait(commit, clock, sleeper)
            available = finish(pending) if pending is not None and pending[1].done() else None
            if available is not None:
                pending = None
            now = clock()
            command = {'kind':'none','id':None,'applied_ns':None,'source_frame_id':None}
            if now < due + PERIOD_NS:
                command = {'kind':'protective','id':f'proxy-stop-{frame}','applied_ns':now,
                           'source_frame_id':None,'control':STOP}
                if (available is not None and available[0] == frame and available[1] is not None
                        and row['transport_error'] is None
                        and available[1] <= commit and available[2].status == 'candidate'):
                    reply = available[2]
                    # Measure new Fast publications. A Slow-owned lease is
                    # neither executed nor counted as a new Fast command.
                    lease = reply.lease
                    if lease is None or lease.fallback_status == 'candidate':
                        command.update(kind='new_plan', id=f'proxy-fast-{frame}', source_frame_id=frame,
                                       control=reply.control if lease is None else lease.fallback_control)
                        row['used_fast_lease_fallback'] = lease is not None
            row['command'] = command
        _wait(origin+frames*PERIOD_NS, clock, sleeper)
        resources = (main_cpu_start or {}, sample_resources())
        if pending is not None:
            finish(pending)  # Drain only after the fixed input schedule ends.
    return raw, origin, resources


def _worker_log(path):
    frames, done, loads = {}, {}, []
    with _bounded(path, 16 * LIMIT).open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            tag, _, payload = line.partition(' ')
            if tag == 'MV_LOADED_MODEL':
                loads.append(json.loads(payload))
            elif tag in ('MV_FRAME_TRACE', 'MV_SLOW_COMPLETION'):
                row = json.loads(payload)
                registry, identifier = (frames, row['frame']) if tag == 'MV_FRAME_TRACE' else (done,row['request_id'])
                if identifier in registry:
                    raise ValueError(f'Duplicate {tag} receipt')
                registry[identifier] = row
    return frames, done, loads


def _wait_worker_frame(path, frame, timeout_s):
    deadline = monotonic_ns()+round(timeout_s*1e9)
    while True:
        try:
            events = _worker_log(path)
        except json.JSONDecodeError:
            events = None  # The relay can split the diagnostic line while it is being written.
        if events is not None and frame in events[0]:
            return events
        if monotonic_ns() >= deadline:
            return events or ({},{},[])
        sleep(.02)


def _clock_ns(value):
    return None if value is None else round(value*1e9)


def bind(rows, worker, completions, mode):
    calls = set()
    for row in rows:
        received = worker.get(row['frame_id'])
        if received is None:
            if row['command']['kind'] == 'new_plan':
                row['unverified_proxy_publication'] = row['command']
                row['command'] = {'kind':'none','id':None,'applied_ns':None,'source_frame_id':None}
            continue
        if (row.get('wire_sha256'), received.get('session'), received.get('study_mode'), received.get('sim_us')) != (
                received['source_sha256'],SESSION,mode,row['frame_id']*FRAME_PERIOD_US):
            raise ValueError('Worker receipt is not bound to the submitted frame, mode and wire SHA')
        ready = _clock_ns(received.get('fast_ready_s'))
        delivered = _clock_ns(received['worker_received_s'])
        if not row['capture_ns'] <= row['wire_opened_ns'] <= delivered or ready is not None and delivered > ready:
            raise ValueError('Worker and scheduler do not share the monotonic clock domain')
        row.update(delivery_ns=delivered, fast_ready_ns=ready, worker_status=received.get('worker_status'),
                   raw_trigger=received.get('trigger'), fast_candidates_sha256=received.get('fast_candidates_sha256'))
        if row['command']['kind'] == 'new_plan' and (ready is None or ready > row['command']['applied_ns']):
            raise ValueError('Publication lacks a timely bound Fast-plan receipt')
        if mode != 'D' or ready is None:
            continue
        trigger = received.get('trigger')
        row['trigger'] = trigger if trigger in ('launched','busy') else 'not_triggered'
        if trigger != 'launched':
            continue
        request = received['slow_request_id']
        if request in calls:
            raise ValueError('Two frames claimed one Slow request')
        calls.add(request)
        completion = completions.get(request) or {}
        submitted = _clock_ns(received['slow_submitted_s'])
        expires = _clock_ns(received['slow_deadline_s'])
        if not 0 < expires-submitted <= SLOW_BUDGET_NS+1:
            raise ValueError('D endpoint does not have the declared ≤300 ms request budget')
        inferred = _clock_ns(completion.get('start_s',received.get('slow_start_s')))
        ended = _clock_ns(completion.get('end_s',received.get('slow_finished_s')))
        if completion.get('status') == 'returned' and (inferred is None or ended is None):
            raise ValueError('Returned Slow response lacks its monotonic inference interval')
        if inferred is not None and (inferred<submitted or ended is not None and ended<inferred):
            raise ValueError('Slow inference clocks are inconsistent')
        if completion.get('status') in ('error','cancelled') or received.get('worker_status') == 'worker_error':
            status = 'error'
        elif ended is None:
            status = 'unfinished'
        elif ended >= expires:
            status = 'timeout'
        elif ended >= row['commit_due_ns']:
            status = 'stale'
        elif received.get('slow_disposition') == 'applied' and received.get('worker_status') == 'slow_changed':
            status = 'usable'  # Worker accepted it, but proxy only records Fast publications.
        else:
            status = 'rejected'  # No current command authority observed; not proof of a veto.
        row['slow'] = {'request_id':request, 'start_ns':submitted, 'inference_start_ns':inferred,
                       'end_ns':ended, 'deadline_ns':expires, 'status':status, 'arbiter':'not_evaluated',
                       'geometry_disposition':completion.get('geometry',received.get('safety_veto')),
                       'completed_within_300ms':ended is not None and 0 <= ended-submitted <= SLOW_BUDGET_NS,
                       'worker_returned_status':completion.get('status')}


def _cgroup():
    try:
        values = dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
        return {'cpu_usage_us':int(values['usage_usec']),
                'memory_current_bytes':int(Path('/sys/fs/cgroup/memory.current').read_text()),
                'memory_lifetime_peak_bytes':int(Path('/sys/fs/cgroup/memory.peak').read_text())}
    except (OSError, KeyError, ValueError):
        return {}


def _verified(loads, endpoint):
    if len(loads) != 1:
        return False
    receipt = loads[0]
    runtime = receipt.get('runtime', {})
    return (receipt.get('status') == 'worker_factory_loaded' and receipt.get('launch_manifest_sha256') == endpoint
            and runtime.get('system') == 'Linux' and runtime.get('machine') == 'x86_64'
            and runtime.get('linux_candidate') is True and runtime.get('model_device') == 'cpu'
            and len(receipt.get('verified_model_assets', {})) >= 7
            and len(receipt.get('verified_alignment_backbones', {})) == 2
            and bool(receipt.get('verified_sparse4d', {}).get('checkpoint_sha256')))


def _rows_file(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')


def _arm(meta, rows):
    detail = summarize_timing(meta, rows)
    main = rows[meta['warmup_frames']:]
    requests = [r['slow'] for r in main if r['slow'] is not None]
    timely = sum(r['completed_within_300ms'] for r in requests)
    detail['proxy_only'] = {'dispatch':dict(Counter(r['dispatch'] for r in main)),
                            'nominal_input_frames':len(main),
                            'wire_exchanges_started':sum('wire_opened_ns' in r for r in main),
                            'worker_received_frames':sum(r['delivery_ns'] is not None for r in main),
                            'fast_banks_ready':sum(r['fast_ready_ns'] is not None for r in main),
                            'raw_trigger_dispositions':dict(Counter(r.get('raw_trigger') or 'unavailable' for r in main)),
                            'observed_late_replies':sum(r.get('exchange_result') == 'candidate' and
                                                        r.get('reply_ns',0)>r['commit_due_ns'] for r in main),
                            'worker_completed_within_300ms_per_launch':fraction(timely,len(requests)),
                            'launches_with_missing_completion_time':sum(r['end_ns'] is None for r in requests),
                            'new_fast_proxy_publications':detail['counts']['commands']['new_plan'],
                            'unverified_proxy_publication_count':sum('unverified_proxy_publication' in r for r in main)}
    return detail


def run_arm(root, output, mode, seed, frames, warmup, stride):
    if (platform.system(), platform.machine()) != ('Linux','x86_64') or mode not in ('A','D') or not 0 <= seed < 2**32:
        raise ValueError('Use the isolated Linux replay with a declared A or D endpoint and seed')
    if not 0 <= warmup < frames <= 2400 or stride not in (1,10):
        raise ValueError('Expected 1–2400 ticks, a shorter warm-up and cadence 1 or 10')
    ready = read_json(_bounded(BRIDGE/'ready.json', LIMIT))
    endpoint = sha256(ready['worker_manifest_sha256'], 'endpoint worker manifest')
    if type(ready['seed']) is not int or ready['paced'] is not True or ready != {
            'mode':mode,'seed':seed,'paced':True,'worker_manifest_sha256':endpoint}:
        raise ValueError('The socket is not the frozen no-wait Linux mode and seed')
    if not all((BRIDGE/name).is_socket() for name in ('frames.sock','diagnostics.sock')):
        raise ValueError('The one-use paced model endpoint is not listening')
    header, workload, samples = load_workload(root)
    output.mkdir()
    log = output/'worker.log'
    relay = REPO/'tools/webots/headless/wire_relay.py'
    command = ['/usr/bin/python3','-I','-B',str(relay)]
    pins = {str(p.relative_to(REPO)):file_sha256(p) for p in (relay, Path(__file__).resolve(),
            WIRE/'carla_wire.py', WIRE/'carla_frame_supervisor.py', WIRE/'study/diagnostics_timing.py')}
    execution = Path('/execution.json')
    exec_sha = file_sha256(_bounded(execution,LIMIT)) if execution.is_file() else None
    meta_equipment = {'os':platform.system(),'arch':platform.machine(),'profile':platform.release(),'execution_sha256':exec_sha}
    write_json(output/'start.json', {'command':command,'scope':SCOPE,'ready':ready,'workload_sha256':workload,
                                    'frames':frames,'warmup':warmup,'stride':stride,'execution_sha256':exec_sha,
                                    'input_hashes':pins})
    with log.open('xb') as diag:
        with FrameSupervisor(command,allow_steering=True,stderr_file=diag) as supervisor:
            primes = []
            for frame,budget in ((0,90.),(10,12.)):
                wire,opened,arrived,reply = _exchange(supervisor, frame, samples[frame//SAMPLE_TICKS],monotonic_ns,budget)
                primes.append({'frame':frame,'source_sha256':wire,'elapsed_ns':arrived-opened,'status':reply.status,
                               'retired':supervisor.retired_reason})
                if supervisor.retired_reason is not None:
                    break
            worker,_,loads = _wait_worker_frame(log,10,2.)
            sleep(.35)  # Outside the pulse schedule; a prime request is not a measured launch.
            prime = worker.get(10,{})
            primed = (supervisor.retired_reason is None and len(primes)==2 and prime.get('fast_ready_s') is not None
                      and prime.get('source_sha256')==primes[-1]['source_sha256'] and prime.get('study_mode')==mode)
            genuine = _verified(loads, endpoint)
            write_json(output/'priming.json', {'premain_exchanges':primes,'fast_bank_warmed':primed,
                                              'real_cpu_models_verified':genuine})
            if not primed or not genuine:
                raise RuntimeError('Model launch/real Fast prime was not verified; see priming.json and worker.log')
            rows, origin, resources = schedule(supervisor,samples,frames,warmup,stride,mode,sample_resources=_cgroup)
            sleep(.5)  # Outside the pulse interval; keep a recent Slow completion observable at EOF.
            if supervisor.retired_reason is None:
                supervisor._worker.stdin.close()  # Relay sends EOF to the owned one-use worker.
                try:
                    supervisor._worker.wait(timeout=2.)  # Allow relay to drain the side diagnostics socket.
                except TimeoutExpired:
                    pass  # The supervisor reaps its child on exit; missing completions stay censored.
    worker, done, loads = _worker_log(log)
    bind(rows,worker,done,mode)
    _rows_file(output/'frames.jsonl', rows)
    meta = {'schema_version':1, 'scope':SCOPE, 'evidence':'diagnostic', 'mode':mode, 'clock':'monotonic_ns',
            'independent_tick':True, 'wait_for_slow':False, 'first_frame_id':FIRST_FRAME, 'input_hz':20.,
            'input_frames':frames, 'warmup_frames':warmup, 'max_capture_jitter_ms':12.,
            'main_start_ns':origin+warmup*PERIOD_NS, 'main_end_ns':origin+frames*PERIOD_NS,
            'profile_id':f'webots_headless_labeled_replay_20hz_stride{stride}_seed{seed}', 'workload_sha256':workload,
            'workload_source_type':header['source_type'], 'capture_commit_offset_ns':COMMIT_NS,
            'real_models_verified':_verified(loads, endpoint), 'fast_model_sha256':endpoint,
            'trace_sha256':file_sha256(output/'frames.jsonl'), 'worker_log_sha256':file_sha256(log),
            'controller_sha256':canonical_sha256(pins), 'resources':None,
            'equipment':None, 'execution_environment':meta_equipment,
            'resource_measurements':{'scope':'scheduler/relay cgroup only; separate model not measured',
                                      'cgroup_main_start':resources[0], 'cgroup_main_end':resources[1]},
            'physical_actuator_evidence':False, 'slow_response_clock':'worker model completion minus request submission',
            'limitations':'Repeated source excerpts, replay labels are not new physical sensor times. No physical commands, Slow polls, Webots rendering or CARLA in this workload.'}
    write_json(output/'meta.json', meta)
    report = _arm(meta,rows)
    write_json(output/'summary.json',report)
    return report


def compare(fast, hybrid, output):
    arms = []
    for path in (fast,hybrid):
        meta = read_json(_bounded(path/'meta.json',LIMIT))
        trace = _bounded(path/'frames.jsonl',16*LIMIT)
        if (meta['scope'] != SCOPE or meta['trace_sha256'] != file_sha256(trace)
                or meta['worker_log_sha256'] != file_sha256(_bounded(path/'worker.log',16*LIMIT))):
            raise ValueError('Timing logs differ from the sealed headless replay receipts')
        arms.append((meta,list(read_rows(trace))))
    report = timing_comparison(*arms)
    report['scope'] = SCOPE
    report['physical_actuator_evidence'] = False
    environment = arms[0][0]['execution_environment']
    actual_binding = bool(environment.get('execution_sha256')) and environment == arms[1][0]['execution_environment']
    report['attested_execution_match'] = actual_binding and report['matched_workload_and_equipment']
    if not actual_binding:
        report['matched_workload_and_equipment'] = False
    for row, (meta, data) in zip(report['arms'], arms, strict=True):
        row['proxy_only'] = _arm(meta, data)['proxy_only']
    write_json(output, report)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest='action',required=True)
    prep = sub.add_parser('prepare')
    origin = prep.add_mutually_exclusive_group(required=True)
    origin.add_argument('--source-attempt',type=Path)
    origin.add_argument('--synthetic',action='store_true')
    prep.add_argument('--source-frame',type=int,action='append')
    run = sub.add_parser('run')
    run.add_argument('--workload',type=Path,required=True)
    run.add_argument('--mode',choices=('A','D'),required=True)
    run.add_argument('--seed',type=int,default=0)
    run.add_argument('--frames',type=int,default=200)
    run.add_argument('--warmup',type=int,default=20)
    run.add_argument('--stride',type=int,choices=(1,10),default=1)
    pair = sub.add_parser('compare')
    pair.add_argument('--fast',type=Path,required=True)
    pair.add_argument('--hybrid',type=Path,required=True)
    for phase in (prep,run,pair):
        phase.add_argument('--output',type=Path,required=True)
    args = cli.parse_args(argv)
    try:
        if args.action == 'prepare':
            result = prepare(args.output,args.source_attempt,args.source_frame)
        elif args.action == 'run':
            result = run_arm(args.workload,args.output,args.mode,args.seed,args.frames,args.warmup,args.stride)
        else:
            result = compare(args.fast,args.hybrid,args.output)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, zlib.error) as error:
        cli.exit(2, f'Headless sensor replay: {error}\n')
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__ == '__main__':
    main()
