"""Freeze, resume and score the local Webots A/B/C/D study (never Bench2Drive)."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
from math import isclose, isfinite
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Both entry points are called study.py/study; importing the existing
# statistical helpers under an explicit private namespace avoids collisions.
_PACKAGE = '_mv_bench2drive_study'
_helper_dir = REPO / 'scripts/bench2drive/study'
if _PACKAGE not in sys.modules:
    package_spec = importlib.util.spec_from_loader(_PACKAGE, loader=None, is_package=True)
    helper_package = importlib.util.module_from_spec(package_spec)
    helper_package.__path__ = [str(_helper_dir)]
    sys.modules[_PACKAGE] = helper_package
from _mv_bench2drive_study.diagnostics_io import canonical_sha256, file_sha256, read_json, read_rows, sha256, write_json
from _mv_bench2drive_study.route_inference import ANALYSIS_SEED, BOOTSTRAP_SAMPLES, COMPARISONS, RoutePair, estimate, holm


SCOPE = 'webots_local'
MODES = tuple('ABCD')
PROFILES = ('smoke', 'dev', 'final')
CONTACT_TARGET = .75
SUCCESS_MARGIN_PP = -5.
STEP_S = .05
ALL_STATUS = ('completed', 'agent_failure', 'technical_failure', 'incomplete', 'invalid', 'missing')
TERMINAL = {'completed', 'agent_failure'}
_ROUTE_ID = re.compile(r'[a-z][a-z0-9-]{0,47}')
_ATTEMPT_ID = re.compile(r'attempt-([0-9]{4})')
_WORLD_FLAGS = ('--mode=fast', '--batch', '--stdout', '--stderr')
_SNAPSHOT_SUFFIXES = {'.py', '.ini', '.proto', '.png', '.jpg', '.jpeg', '.wbt', '.obj', '.mtl'}
_DEFAULT_ROUTES = (
    ('calibration', 'smoke', False, 'scripted camera-and-actuator commissioning'),
    ('contact-check', 'smoke', False, 'programmed positive control of the referee'),
    ('pedestrian-clear', 'dev', True, 'visible crossing and planner setup'),
    ('pedestrian-occluded', 'final', True, None),
    ('pedestrian-occluded-mirror', 'final', True, None),
    ('side-crossing', 'final', True, None),
)
_CAMERAS = {'CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_L2', 'CAM_R2', 'CAM_B0'}
_STATUS_REFEREE = {'goal', 'contact', 'timeout', 'off_road', 'agent_failure', 'end_without_goal', 'blocked'}
_CONTACT_TYPES = {'pedestrian', 'vehicle', 'static'}
_RAW_OUTCOME_SCOPE = 'webots_local_physics'
_TRACE_SIZE_LIMIT = 128 * 1024 * 1024
_COMPARISONS = tuple(f'{alt}-{base}' for alt,base in COMPARISONS)
_ARTIFACTS = ('start.json', 'webots.log', 'worker.log', 'trace.jsonl', 'referee.jsonl', 'evaluator.json',
              'driver-status.json', 'timing-profile.json', 'images.jsonl', 'project/worlds/episode.wbt')


def _when():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _ref(path):
    return {'path': str(path), 'sha256': file_sha256(path)}


def _tree_inputs():
    areas = [REPO / 'src/hybrid_drive', REPO / 'scripts/bench2drive/study', HERE]
    paths = {f for base in areas for f in base.rglob('*') if f.is_file() and f.suffix in _SNAPSHOT_SUFFIXES
             and '__pycache__' not in f.parts and not f.name.startswith('test_')}
    paths.update(REPO.glob('scripts/bench2drive/*.py'))
    return {f.relative_to(REPO).as_posix(): file_sha256(f) for f in sorted(paths) if not f.name.startswith('test_')}


def _env_snapshot(python):
    probe = 'import importlib.metadata as m,json,sys; print(json.dumps({"python":sys.version,"packages":sorted((d.metadata.get("Name"),d.version) for d in m.distributions() if d.metadata.get("Name"))}))'
    return json.loads(subprocess.check_output([str(python), '-B', '-s', '-c', probe], text=True, timeout=15))


def _version(exe):
    version = exe.parent.parent / 'Resources/version.txt'
    if not version.is_file():
        version = exe.parent / 'resources/version.txt'
    if not version.is_file():
        raise ValueError('expected an unpacked official Webots binary and adjacent version.txt')
    return version.read_text(encoding='ascii').strip()


def _declared_weights(worker):
    model = read_json(worker)
    if Path(model['repository']).resolve() != REPO:
        raise ValueError('model runtime manifest must point at this MV checkout')
    assets = model['model_assets']
    if not assets or not model['repository_sources']:
        raise ValueError('model runtime manifest lacks pinned source or weight digests')
    for path, digest in assets.items():
        p = Path(path)
        if p.is_absolute() or '..' in p.parts or not (Path(model['model_base']) / p).is_file():
            raise ValueError(f'missing or unsafe relative model artifact: {path}')
        sha256(digest, path)
    sparse = model['sparse4d_assets']['checkpoint_sha256']
    sha256(sparse, 'independent detector checkpoint')
    if not (Path(model['sparse4d_runtime']) / 'official.pth').is_file():
        raise ValueError('independent detector checkpoint file is missing')
    return {'native_asset_sha256': assets, 'independent_detector_sha256': sparse,
            'verification': 'paths checked before launch; native launcher verifies file digests during loading'}


def _read_routes(path):
    rows = (read_json(path)['routes'] if path is not None else
            [{'route_id': name, 'scenario': name, 'cohort': split, 'conflict_slice': conflict, 'tuning_reason': why}
             for name, split, conflict, why in _DEFAULT_ROUTES])
    if not isinstance(rows, list) or not rows:
        raise ValueError('route inventory must contain at least one configured study episode')
    check = []
    for row in rows:
        if (row.get('cohort') not in PROFILES or type(row.get('conflict_slice')) is not bool
                or not all(isinstance(row.get(key), str) and _ROUTE_ID.fullmatch(row[key])
                           for key in ('route_id', 'scenario'))):
            raise ValueError('invalid route ID, scenario, conflict_slice or cohort')
        why = row.get('tuning_reason')
        if row['cohort'] != 'final' and (not isinstance(why, str) or not why):
            raise ValueError('smoke and dev need explicit exclusion reasons')
        if row['cohort'] == 'final' and why is not None:
            raise ValueError('holdout routes cannot be already used for tuning')
        if type(row.get('parameters', {})) is not dict:
            raise ValueError('route parameters must be an object')
        check.append({**row, 'tuning': row['cohort'] != 'final'})
    if len({r['route_id'] for r in check}) != len(check):
        raise ValueError('duplicate study route IDs')
    topology = [(r['scenario'], canonical_sha256(r.get('parameters', {}))) for r in check]
    if len(set(topology)) != len(check):
        raise ValueError('identical configured world occurs twice in the split')
    return check


def _episodes(manifest):
    # A truncated serial launch sees every frozen world at the first seed
    # before repeating any one world; all four arms stay adjacent as a block.
    for seed in manifest['seeds']:
        for route in manifest['routes']:
            for mode in manifest['modes']:
                yield route, seed, mode


@contextmanager
def _lock(run):
    with (run / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('this local run is already in use') from exc
        yield


def _read_manifest(run):
    path = run / 'manifest.json'
    raw = read_json(path)
    if (raw.get('schema_version'), raw.get('scope')) != (1, SCOPE):
        raise ValueError('not a frozen local Webots study')
    if read_json(run / 'manifest-integrity.json') != {'manifest_sha256': file_sha256(path)}:
        raise ValueError('the run manifest changed after preregistration')
    return raw


def _absolute_path(value, executable=False):
    path = Path(value).absolute()  # Keep the venv interpreter symlink itself in the command.
    if '\n' in str(path) or not path.is_file() or executable and not os.access(path, os.X_OK):
        raise ValueError(f'missing file or executable: {path}')
    return path


def freeze(run, profile, exe, worker, python, inventory, max_wall_s, proto_root, port=38125):
    from world import ASSET_SHA256, SCENARIOS, verify_assets

    if profile not in PROFILES or not 1 <= max_wall_s <= 3_600 or not 1024 <= port <= 65535:
        raise ValueError('expected a local study profile and a bounded episode timeout')
    exe, python = _absolute_path(exe, True), _absolute_path(python, True)
    worker = _absolute_path(worker) if worker else None
    proto_root = verify_assets(proto_root)
    proto_refs = {name: _ref(proto_root / name) for name in sorted(ASSET_SHA256)}
    if profile != 'smoke' and worker is None:
        raise ValueError('route experiments require a native model manifest')
    version = _version(exe)
    if version != 'R2027a':
        raise ValueError('the local world protocol is frozen for Webots R2027a')
    all_routes = _read_routes(inventory)
    if any(r['scenario'] not in SCENARIOS for r in all_routes):
        raise ValueError('an inventory row does not name a registered Webots world')
    routes = [r for r in all_routes if r['cohort'] == profile]
    if not routes:
        raise ValueError(f'no routes preregistered for {profile}')
    seeds = [0] if profile == 'smoke' else [73] if profile == 'dev' else list(range(5))
    modes = ['P'] if profile == 'smoke' else list(MODES)
    manifest = {
        'schema_version': 1, 'scope': SCOPE, 'profile': profile, 'created_utc': _when(),
        'stand': {'system': platform.system(), 'machine': platform.machine(), 'release': platform.release(),
                  'webots_version': version, 'physics_tick_s': STEP_S, 'time_profile': 'lockstep_step_owned',
                  'model_observation_stride_ticks': 1 if profile == 'smoke' else 10,
                  'note': 'Mac-native Webots simulation is not an official CARLA or continuous 1× result'},
        'routes': routes, 'seeds': seeds, 'modes': modes, 'planned_episodes': len(routes) * len(seeds) * len(modes),
        'excluded_routes': [r for r in all_routes if r['cohort'] != profile],
        'parameters_source': _ref(inventory.absolute()) if inventory else None,
        'bootstrap_samples': BOOTSTRAP_SAMPLES, 'analysis_seed': ANALYSIS_SEED,
        'thresholds': {'contact_ratio_upper': CONTACT_TARGET, 'success_delta_lower_pp': SUCCESS_MARGIN_PP},
        'secondary_family': [f'{alt}-{base}:{endpoint}' for alt, base in COMPARISONS[1:] for endpoint in ('contact', 'success')],
        'success_rule': 'referee records reaching the frozen goal at or before the episode deadline, with no contact and no agent failure',
        'experiment_modes': {'A': 'Fast', 'B': 'Fast+geometry', 'C': 'Fast+Slow', 'D': 'Fast+Slow+Safety Veto',
                             'P': 'plain test controller; never a model or a study arm'},
        'files': {'webots': _ref(exe), 'interpreter': _ref(python),
                  'worker_manifest': _ref(worker) if worker else None},
        'bindings': {'worker_model': _declared_weights(worker) if worker else None, 'code_sha256': _tree_inputs(),
                     'proto_root': str(proto_root), 'proto_assets': proto_refs,
                     'environment': _env_snapshot(python), 'repo': str(REPO)},
        'command_policy': {'flags': [*_WORLD_FLAGS, f'--port={port}'], 'max_wall_s': max_wall_s,
                           'retries': 'only failure to start before a process existed; uncertain starts remain incomplete'},
    }
    run.mkdir(parents=True, exist_ok=True)
    with _lock(run):
        if (run / 'episodes').exists():
            raise ValueError('a study cannot be re-frozen after attempts exist')
        write_json(run / 'manifest.json', manifest)
        write_json(run / 'manifest-integrity.json', {'manifest_sha256': file_sha256(run / 'manifest.json')})
    return manifest


def _recheck(manifest):
    for ref in (*manifest['files'].values(), manifest['parameters_source'], *manifest['bindings']['proto_assets'].values()):
        if ref and _ref(Path(ref['path'])) != ref:
            raise ValueError(f'referenced study input changed: {ref["path"]}')
    if (manifest['bindings']['repo'] != str(REPO) or manifest['bindings']['code_sha256'] != _tree_inputs()
            or manifest['bindings']['environment'] != _env_snapshot(Path(manifest['files']['interpreter']['path']))):
        raise ValueError('code or Python environment drifted from the frozen study')
    if manifest['stand']['system'] != platform.system() or manifest['stand']['machine'] != platform.machine():
        raise ValueError('run host does not match the frozen platform')


def _try_dirs(run, route, seed, mode):
    root = run / 'episodes' / route['route_id'] / str(seed) / mode
    paths = sorted(root.glob('attempt-*'))
    if any(not p.is_dir() or p.is_symlink() or p.name != f'attempt-{i:04d}' for i,p in enumerate(paths,1)):
        raise ValueError(f'noncontiguous attempts for {route["route_id"]} × {seed} × {mode}')
    return root, paths


def run_plan(run, limit=None, retry_technical=False, max_attempts=2):
    if limit is not None and (type(limit) is not int or limit < 1) or not 1 <= max_attempts <= 9:
        raise ValueError('invalid study run/attempt limit')
    with _lock(run):
        manifest = _read_manifest(run)
        _recheck(manifest)
        counts = Counter()
        for route, seed, mode in _episodes(manifest):
            if limit is not None and counts['started'] >= limit:
                break
            root, paths = _try_dirs(run, route, seed, mode)
            if paths:
                state = _load_terminal(root, route, seed, mode, paths)
                if state['status'] in TERMINAL:
                    counts['skipped_existing_outcomes'] += 1
                    continue
                if (state['status'] != 'technical_failure' or not retry_technical or len(paths) >= max_attempts):
                    counts['skipped_unresolved'] += 1
                    continue
            number = len(paths) + 1
            attempt = root / f'attempt-{number:04d}'
            status = _launch(manifest, route, seed, mode, number, attempt)
            counts['started'] += 1
            counts[status] += 1
    return dict(counts)


def _materialize(attempt, route, seed, interpreter, proto_root):
    from world import render_world

    project = attempt / 'project'
    path = project / 'worlds/episode.wbt'
    path.parent.mkdir(parents=True)
    shutil.copytree(HERE / 'controllers', project / 'controllers', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for child in (project / 'controllers').iterdir():
        if child.is_dir() and (child / f'{child.name}.py').is_file():
            ini = child / 'runtime.ini'
            text = ini.read_text() if ini.exists() else ''
            if re.search(r'^\s*\[python\]\s*$', text, flags=re.MULTILINE | re.IGNORECASE):
                raise ValueError('controller runtime.ini already overrides the pinned Python command')
            ini.write_text(text + f'\n[python]\nCOMMAND = {interpreter}\n', encoding='utf-8')
    if (HERE / 'protos').is_dir():
        shutil.copytree(HERE / 'protos', project / 'protos')
    if route.get('parameters'):
        raise ValueError('the current local world supports named preregistered variants only')
    path.write_text(render_world(route['scenario'], seed, Path(proto_root)), encoding='utf-8')
    return path


def _controller_env(m, route, seed, mode, attempt):
    files = m['files']
    worker = files['worker_manifest']
    home = attempt / 'home'
    for path in (home / '.config', home / '.cache', home / 'tmp'):
        path.mkdir(parents=True, exist_ok=True)
    chosen = {'MV_WEBOTS_ATTEMPT': str(attempt), 'MV_WEBOTS_MODE': mode, 'MV_WEBOTS_SEED': str(seed),
              'MV_WEBOTS_ROUTE_ID': route['route_id'], 'MV_WEBOTS_SCENARIO': route['scenario'],
              'MV_WEBOTS_REPO': str(REPO), 'MV_WEBOTS_WORKER_MANIFEST': worker['path'] if worker else '',
              'MV_WEBOTS_OBSERVATION_STRIDE': str(m['stand']['model_observation_stride_ticks']),
              'MV_WEBOTS_PACED': '0', 'PYTHONHASHSEED': str(seed), 'PYTHONDONTWRITEBYTECODE': '1',
              'PYTHONNOUSERSITE': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'VECLIB_MAXIMUM_THREADS': '2',
              'HOME': str(home), 'CFFIXED_USER_HOME': str(home), 'XDG_CONFIG_HOME': str(home/'.config'),
              'XDG_CACHE_HOME': str(home/'.cache'), 'TMPDIR': str(home/'tmp')}
    if mode == 'P':
        chosen['MV_WEBOTS_PROBE'] = 'straight_contact' if route['scenario'] == 'contact-check' else 'calibration'
    env = {k: v for k,v in os.environ.items() if not k.startswith('MV_WEBOTS_')}
    for key in ('PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONPATH', '__PYVENV_LAUNCHER__'):
        env.pop(key, None)
    env['PATH'] = str(Path(files['interpreter']['path']).parent) + os.pathsep + env.get('PATH', os.defpath)
    return {**env, **chosen}, chosen


def _launch(m, route, seed, mode, number, attempt):
    attempt.mkdir(parents=True)
    identity = _identity(route, seed, mode, number)
    path = _materialize(attempt, route, seed, m['files']['interpreter']['path'], m['bindings']['proto_root'])
    env, chosen = _controller_env(m, route, seed, mode, attempt)
    command = [m['files']['webots']['path'], *m['command_policy']['flags'], str(path)]
    started = monotonic()
    write_json(attempt / 'start.json', {**identity, 'world_sha256': file_sha256(path),
               'command': command, 'controller_env': chosen, 'started_utc': _when()})
    code = None
    reason = 'no_terminal_referee_record'
    status = 'incomplete'
    with (attempt / 'webots.log').open('xb') as log:
        try:
            process = subprocess.Popen(command, cwd=path.parent.parent, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        except OSError as exc:
            status, reason = 'technical_failure', f'spawn: {exc}'
        else:
            try:
                code = process.wait(timeout=m['command_policy']['max_wall_s'])
            except subprocess.TimeoutExpired:
                reason = 'wall_watchdog; cannot distinguish host and agent without terminal evaluator'
                code = _terminate(process)
            except BaseException:
                _terminate(process)
                raise  # Keep start/logs; never silently repeat a started episode.
    try:
        outcome = _checked_outcome(attempt, route, seed, mode)
    except (OSError, KeyError, TypeError, ValueError):
        outcome = None
    if outcome is not None and status != 'technical_failure':
        status = 'completed' if outcome['goal_reached'] else 'agent_failure'
        reason = outcome['terminal_reason']
    pins = {name: file_sha256(attempt / name) for name in _ARTIFACTS
            if (attempt / name).is_file()}
    write_json(attempt / 'attempt.json', {**identity, 'status': status, 'reason': reason, 'exit_code': code,
               'finalized_utc': _when(), 'duration_wall_s': monotonic() - started, 'artifacts': pins})
    return status


def _terminate(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            return process.wait(timeout=5.)
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError('the owned Webots simulator process did not terminate')


def _identity(route, seed, mode, number):
    return {'schema_version': 1, 'scope': SCOPE, 'route_id': route['route_id'], 'scenario': route['scenario'],
            'seed': seed, 'mode': mode, 'attempt': number}


def _bounded_rows(path):
    if path.stat().st_size > _TRACE_SIZE_LIMIT:
        raise ValueError(f'oversized local physics trace: {path.name}')
    return list(read_rows(path))


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _trace_clock(rows):
    for frame, row in enumerate(rows, 1):
        if (type(row.get('frame_id')) is not int or row['frame_id'] != frame or not _number(row.get('sim_time_s'))
                or not isclose(row['sim_time_s'], STEP_S * frame, rel_tol=0., abs_tol=1e-6)):
            raise ValueError('missing or displaced Webots referee/driver tick')


def _contact_types(data):
    if not isinstance(data, list) or not all(isinstance(value, str) and value in _CONTACT_TYPES for value in data):
        raise ValueError('unexpected referee collision type')
    return set(data)


def _checked_outcome(attempt, route, seed, mode):
    raw = read_json(attempt / 'evaluator.json')
    if ((raw['schema_version'], raw['scope'], raw['scenario'], raw['seed']) !=
            (1, _RAW_OUTCOME_SCOPE, route['scenario'], seed) or type(raw['schema_version']) is not int
            or type(raw['seed']) is not int or raw.get('mode', mode) != mode):
        raise ValueError('referee outcome identity does not match the planned episode')
    status = raw['status']
    if status not in _STATUS_REFEREE or raw.get('terminal_reason') != status:
        raise ValueError('nonterminal or unknown Webots referee status')
    traces = _bounded_rows(attempt / 'referee.jsonl')
    if not traces or type(raw['frame_count']) is not int or len(traces) != raw['frame_count']:
        raise ValueError('referee record is missing the complete physics trace')
    _trace_clock(traces)
    if any((row.get('scope'), row.get('scenario'), row.get('seed')) != (_RAW_OUTCOME_SCOPE, route['scenario'], seed)
           for row in traces) or any(row.get('terminal_status') is not None for row in traces[:-1]):
        raise ValueError('referee trace mixes world identity or premature termination')
    if traces[-1].get('terminal_status') != status:
        raise ValueError('referee terminal status differs from the final physics tick')
    controls = raw['collision_types']
    contacts = _contact_types(controls)
    observed = [_contact_types(row.get('contact_types', row.get('collision_types'))) for row in traces]
    if contacts != set().union(*observed) or len(contacts) != len(controls):
        raise ValueError('referee contact labels contradict the raw per-tick physics trace')
    first = next((i for i, types in enumerate(observed, 1) if types), None)
    if raw['first_contact_frame'] != first or first is not None and type(raw['first_contact_frame']) is not int:
        raise ValueError('referee first contact differs from the raw trace')
    if (status == 'contact') != bool(contacts):
        raise ValueError('the frozen referee must terminate on contact')
    accum, length = raw['progress_m'], raw['route_length_m']
    goal = status == 'goal'
    if (not _number(accum) or not _number(length) or length <= 0 or accum < 0 or accum > length + .05
            or type(raw['success']) is not bool or raw['success'] != goal):
        raise ValueError('referee completion or route progress is inconsistent')
    if (goal and accum < length - .2) or (not goal and status == 'timeout' and accum >= length):
        raise ValueError('referee terminal status and route progress disagree')
    tail = traces[-1].get('progress_m')
    if tail is not None and (not _number(tail) or not isclose(accum, tail, rel_tol=0., abs_tol=1e-6)):
        raise ValueError('referee progress differs from the last raw physics tick')
    return {'goal_reached': goal, 'success': goal and not contacts,
            'terminal_reason': status, 'contact': bool(contacts), 'collision_types': sorted(contacts),
            'first_contact_frame': first, 'progress_m': accum, 'route_length_m': length, 'referee_frames': len(traces)}


def _record(path, route, seed, mode, attempt):
    info_path = path / 'attempt.json'
    if not info_path.is_file():
        return {'status': 'incomplete', 'reason': 'attempt_not_finalized', 'path': path}
    try:
        info = read_json(info_path)
        ident = _identity(route, seed, mode, attempt)
        if any(type(info.get(k)) is not type(v) or info[k] != v for k,v in ident.items()):
            raise ValueError('attempt identity mismatch')
        status = info['status']
        if status not in ALL_STATUS[:4] or not isinstance(info['reason'], str):
            raise ValueError('unknown attempt status')
        artifacts = info['artifacts']
        if not isinstance(artifacts, dict):
            raise ValueError('missing attempt file checksums')
        for name in _ARTIFACTS:
            if name in artifacts and file_sha256(path / name) != artifacts[name]:
                raise ValueError(f'episode artifact checksum mismatch: {name}')
        if status == 'technical_failure' and (not info['reason'].startswith('spawn: ') or info['exit_code'] is not None
                or any((path / name).exists() for name in ('evaluator.json', 'referee.jsonl', 'trace.jsonl', 'worker.log'))):
            raise ValueError('technical status would exclude a started attempt')
        result = {**info, 'path': path}
        if status in TERMINAL:
            if not {'evaluator.json', 'referee.jsonl', 'start.json', 'project/worlds/episode.wbt'} <= artifacts.keys():
                raise ValueError('referee/physics artifacts were not preserved')
            metrics = _checked_outcome(path, route, seed, mode)
            if (status == 'completed') != metrics['goal_reached']:
                raise ValueError('launcher status contradicts the terminal referee outcome')
            result.update(metrics)
        return result
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return {'status': 'invalid', 'reason': str(exc), 'path': path}


def _load_terminal(root, route, seed, mode, paths):
    records = [_record(path, route, seed, mode, n) for n,path in enumerate(paths,1)]
    if not records:
        return {'status': 'missing', 'reason': 'no_attempt', 'attempt_count': 0, 'path': root, 'attempts': []}
    terminal = next((i for i,e in enumerate(records) if e['status'] != 'technical_failure'), None)
    result = (records[-1] if terminal is None or terminal == len(records)-1 else
              {'status': 'invalid', 'reason': 'retry_after_started_or_terminal_attempt', 'path': root})
    return {**result, 'attempt_count': len(records), 'attempts': records}


def _worker_frames(path):
    if path.stat().st_size > _TRACE_SIZE_LIMIT:
        raise ValueError('oversized Webots worker log')
    frames, loads = {}, []
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            mark, _, payload = line.partition(' ')
            if mark == 'MV_FRAME_TRACE':
                w = json.loads(payload)
                key = (w['frame'], sha256(w['source_sha256'], 'worker source_sha256'))
                if key in frames:
                    raise ValueError('duplicate verified frame result from one worker')
                frames[key] = w
            elif mark == 'MV_LOADED_MODEL':
                loads.append(json.loads(payload))
    return frames, loads


def _native_verified(loads, manifest):
    ref = manifest['files']['worker_manifest']
    if ref is None or len(loads) != 1:
        return False
    load = loads[0]
    assets = manifest['bindings']['worker_model']
    runtime = load.get('runtime', {})
    return (load.get('launch_manifest_sha256') == ref['sha256'] and load.get('status') == 'worker_factory_loaded'
            and runtime.get('system') == manifest['stand']['system'] and runtime.get('machine') == manifest['stand']['machine']
            and load.get('verified_model_assets') == assets['native_asset_sha256']
            and load.get('verified_sparse4d', {}).get('checkpoint_sha256') == assets['independent_detector_sha256'])


def _canonical_control(row):
    values = row.get('actuator_readback')
    command = row.get('command', {})
    if row.get('command_applied', command.get('applied')) is not True or not isinstance(values, dict) or not values:
        return None
    if (set(values) != {'steer_rad','throttle','brake','gear'} or not all(_number(v) for v in values.values())
            or type(values['gear']) is not int or values['gear'] != 1
            or not -.75 <= values['steer_rad'] <= .75 or not (0 <= values['throttle'] <= 1 and 0 <= values['brake'] <= 1)
            or not isinstance(row.get('next_sensor'), dict) or row['next_sensor'].get('frame_id') != row['frame_id']+1):
        raise ValueError('invalid native actuator target list')
    requests = row.get('actuator')
    if (not isinstance(requests, dict) or requests.keys() != values.keys()
            or not all(_number(v) for v in requests.values()) or abs(requests['steer_rad']) > .55
            or not all(isclose(requests[k], values[k],rel_tol=0.,abs_tol=1e-8) for k in ('gear','brake','throttle'))
            or (abs(requests['steer_rad']) >= 1e-8 and requests['steer_rad'] * values['steer_rad'] <= 0)):
        return None
    return tuple(sorted(values.items()))


def _controls_equal(a, b):
    # Native steering position can still be converging on the target. Compare
    # actual next-tick values, allowing only the readback's numeric tolerance.
    return all(k == j and isclose(v, w, rel_tol=0., abs_tol=1e-8) for (k,v),(j,w) in zip(a,b,strict=True))


def _driver_info(episode, manifest):
    if episode['status'] not in TERMINAL or 'trace.jsonl' not in episode['artifacts']:
        return [], {}, False, 'trace_unavailable'
    path = episode['path']
    try:
        rows = _bounded_rows(path / 'trace.jsonl')
        _trace_clock(rows)
        for row, later in zip(rows, rows[1:]):
            next_sensor = row.get('next_sensor')
            if row.get('command_applied') is True and (not isinstance(next_sensor,dict)
                    or next_sensor.get('frame_id') != later['frame_id']
                    or next_sensor.get('camera_sha256') != later.get('camera_sha256')):
                raise ValueError('actuator readback is not tied to the actual next camera capture')
            _canonical_control(row)
        if rows and rows[-1].get('command_applied') is True:
            raise ValueError('last command lacks a later capture in the same trace')
        workers, loads = _worker_frames(path / 'worker.log') if 'worker.log' in episode['artifacts'] else ({}, [])
        verified = _native_verified(loads, manifest)
    except (OSError, KeyError, TypeError, ValueError):
        return [], {}, False, 'trace_malformed'
    return rows, workers, verified, 'valid_trace'


def _model_bank(row, workers):
    wire = row.get('wire_sha256')
    if wire is None:
        return None, None
    worker = workers.get((row['frame_id'], sha256(wire, 'driver wire')))
    if not worker:
        return None, None
    fingerprint, choice = worker.get('fast_candidates_sha256'), worker.get('fast_choice_id')
    if fingerprint is not None:
        sha256(fingerprint, 'worker bank')
    if fingerprint is None or not isinstance(choice, str) or not choice:
        return worker, None
    return worker, (fingerprint, choice)


def _row_physics(trace, terminal_frames):
    return {row['frame_id']: row for row in trace if row['frame_id'] < terminal_frames}


def _prefix(base, alt, label, b_n, a_n):
    b_rows, b_worker, b_verified, b_status = base
    a_rows, a_worker, a_verified, a_status = alt
    out = {'prefix_status': 'trace_unavailable', 'known_applied_commands_differ': None,
           'first_differing_frame': None, 'compared_frames': 0, 'matched_fast_bank_frames': 0}
    if b_status != 'valid_trace' or a_status != 'valid_trace' or not b_rows or not a_rows or not b_n or not a_n:
        return out
    issues = set()
    b_rows, a_rows = _row_physics(b_rows, b_n), _row_physics(a_rows, a_n)
    for frame in range(1, min(b_n, a_n)):
        a, b = a_rows.get(frame), b_rows.get(frame)
        if a is None or b is None:
            issues.add('trace_ends_before_next_evaluated_tick')
            break
        out['compared_frames'] += 1
        a_obs, b_obs = a.get('observation_sha256'), b.get('observation_sha256')
        a_sampled, b_sampled = a.get('camera_sampled', a_obs is not None), b.get('camera_sampled', b_obs is not None)
        if a_sampled != b_sampled or not a_sampled and (a_obs or b_obs):
            issues.add('model_capture_cadence_mismatch')
        elif a_sampled:
            if not a_obs or not b_obs or sha256(a_obs, 'A observation') != sha256(b_obs, 'B observation'):
                issues.add('observations_differ_or_unavailable')
        a_w, a_bank = _model_bank(a, a_worker)
        b_w, b_bank = _model_bank(b, b_worker)
        if (a_w and a_w.get('study_mode') != label[0]) or (b_w and b_w.get('study_mode') != label[2]):
            issues.add('worker_mode_mismatch')
        if bool(a.get('wire_sha256')) != bool(b.get('wire_sha256')):
            issues.add('worker_capture_schedule_differs')
        if a_bank is not None and a_bank == b_bank:
            out['matched_fast_bank_frames'] += 1
        elif a_bank != b_bank or a.get('command', {}).get('kind') == 'new_plan' or b.get('command', {}).get('kind') == 'new_plan':
            issues.add('fast_bank_or_initial_choice_differs_or_unavailable')
        elif (a.get('wire_sha256') and not a_w) or (b.get('wire_sha256') and not b_w):
            issues.add('worker_witness_does_not_match_wire')
        if label == 'D-C' and a_bank and b_bank:
            evidence = ('trigger', 'fast_contact_time_s', 'occluded_cells', 'corridor_cells', 'slow_proposed_id')
            if (any(a_w.get(key) != b_w.get(key) for key in evidence)
                    or ('slow_proposed_id' in a_w) != ('slow_proposed_id' in b_w)):
                issues.add('slow_trigger_or_nomination_mismatch')
        a_control, b_control = _canonical_control(a), _canonical_control(b)
        if a_control is None or b_control is None:
            issues.add('actuator_application_unconfirmed')
            break
        if not _controls_equal(a_control, b_control):
            out.update(known_applied_commands_differ=True, first_differing_frame=frame)
            if a_bank is None or b_bank is None or not a_sampled or not b_sampled:
                issues.add('unbound_first_applied_difference')
            break
    else:
        if a_n == b_n:
            out['known_applied_commands_differ'] = False
        else:
            issues.add('different_terminal_tick_without_applied_divergence')
    if not out['matched_fast_bank_frames']:
        issues.add('no_common_fast_bank')
    if not (b_verified and a_verified):
        issues.add('same_native_models_not_verified')
    out['prefix_status'] = ';'.join(sorted(issues)) if issues else 'verified'
    return out


def _interventions(episode, trace, mode):
    rows, workers, verified, status = trace
    key = {'trace_status': status, 'native_weights_verified': verified, 'valid_driver_frames': len(rows)}
    if not rows:
        return key
    counts = Counter()
    for row in rows:
        kind = row.get('command', {}).get('kind')
        control = _canonical_control(row)
        counts['protective_ticks'] += kind == 'protective' and control is not None
        counts['held_ticks'] += kind == 'held' and control is not None
        counts['new_plan_ticks'] += kind == 'new_plan' and control is not None
        counts['transport_error_ticks'] += row.get('transport_status') is not None
        w, bank = _model_bank(row, workers)
        counts['wired_ticks'] += row.get('wire_sha256') is not None
        counts['worker_joined_ticks'] += w is not None
        if w is None or w.get('study_mode') != mode:
            continue
        launched = w.get('trigger') == 'launched'
        counts['slow_launches'] += launched
        counts['slow_busy_ticks'] += w.get('trigger') == 'busy'
        counts['slow_timeouts'] += launched and w.get('worker_status') in ('slow_wait_expired','slow_reply_expired')
        evaluated = w.get('safety_veto') is not None and w.get('slow_proposed_id') is not None
        counts['veto_nominations'] += evaluated
        counts['veto_rejections'] += evaluated and w.get('safety_veto') != 'applied'
        selected = w.get('selected_id')
        if bank is None or selected is None or control is None or kind != 'new_plan':
            continue
        # A parent may retire a Slow lease and use Fast. Match the actual request
        # to the worker result, rather than calling every nomination an intervention.
        candidate = w.get('control')
        values = row.get('command', {}).get('values')
        match = (isinstance(candidate, list) and len(candidate) == 3 and isinstance(values, list) and len(values) == 3
                 and [candidate[1], candidate[2], candidate[0]] == values)
        fallback = (w.get('lease') or {}).get('control')
        if not match or fallback == candidate:
            counts['unclassified_new_plan_ticks'] += 1
            continue
        counts['classified_new_plan_ticks'] += 1
        counts['changed_from_fast_ticks'] += selected != bank[1]
        counts['slow_applied_ticks'] += launched and selected != bank[1] and row['command'].get('origin') == 'slow'
    return {**key, **dict(counts), 'feedback_qualified_frames': sum(_canonical_control(row) is not None for row in rows)}


def _pair_row(route, seed, alt, base, outcomes, traces):
    route_id = route['route_id']
    b, a = (outcomes[route_id, seed, m] for m in (base, alt))
    label = f'{alt}-{base}'
    proof = _prefix(traces[route_id,seed,base], traces[route_id,seed,alt], label,
                    b.get('referee_frames'), a.get('referee_frames'))
    row = {'route_id': route_id, 'seed': seed, 'comparison': label, 'base_mode': base, 'alternative_mode': alt,
           'base_status': b['status'], 'alternative_status': a['status'], 'base_contact': b.get('contact'),
           'alternative_contact': a.get('contact'), 'base_success': b.get('success'), 'alternative_success': a.get('success'),
           'tuning': route['tuning'], 'conflict_slice': route['conflict_slice'], **proof}
    same = proof['known_applied_commands_differ']
    for metric, good in [('contact', False), ('success', True)]:
        bv, av = row[f'base_{metric}'], row[f'alternative_{metric}']
        if bv is None or av is None:
            result = 'outcome_unavailable'
        elif bv != av:
            result = 'improved' if av == good else 'worsened'
        else:
            result = ('outcome_unchanged_control_changed' if same is True else
                      'outcome_unchanged_control_unchanged' if same is False else 'outcome_unchanged_control_unknown')
        row[f'{metric}_transition'] = result
    return row


def _append_inference(pair_rows, manifest):
    rows, seed_rows = [], []
    p_values = dict.fromkeys(manifest['secondary_family'])
    for label in _COMPARISONS if tuple(manifest['modes']) == MODES else ():
        for endpoint in ('contact', 'success'):
            relative = endpoint == 'contact'
            subset = [p for p in pair_rows if p['comparison'] == label and (not relative or p['conflict_slice'])
                      and (manifest['profile'] != 'final' or not p['tuning'])]
            pl = [RoutePair(p['route_id'], p['seed'], p[f'base_{endpoint}'], p[f'alternative_{endpoint}'],
                            f'base:{p["base_status"]};alternative:{p["alternative_status"]}') for p in subset]
            data = estimate(pl, not relative, relative)
            counts = Counter(p['prefix_status'] for p in subset if p[f'base_{endpoint}'] is not None
                             and p[f'alternative_{endpoint}'] is not None)
            trans = Counter(p[f'{endpoint}_transition'] for p in subset)
            rows.append({'comparison': label, 'endpoint': endpoint, **data, 'prefix_statuses': dict(counts),
                         'verified_prefixes': counts['verified'], 'transitions': dict(trans)})
            if label != 'D-A':
                p_values[f'{label}:{endpoint}'] = data['p_cluster_sign_flip_two_sided']
            for seed in manifest['seeds']:
                values = estimate([p for p in pl if p.seed == seed], not relative, relative, bootstrap=False)
                seed_rows.append({'comparison': label, 'endpoint': endpoint, 'seed': seed, **values})
    adjusted = holm(p_values)
    for row in rows:
        row['holm_adjusted_p'] = adjusted.get(f"{row['comparison']}:{row['endpoint']}")
    return rows, seed_rows, adjusted


def _criteria(rows, profile):
    conclusions = []
    for metric, op, threshold, key, ci_key in [('contact','≤',CONTACT_TARGET,'ratio','ratio_ci95'),
                         ('success','≥',SUCCESS_MARGIN_PP,'difference_pp','difference_ci95_pp')]:
        x = next((r for r in rows if r['comparison'] == 'D-A' and r['endpoint'] == metric), {})
        value, ci = x.get(key), x.get(ci_key)
        pairs = x.get('matched_pairs',0)
        reason = ('no_paired_terminal_episodes' if not pairs else 'not_holdout_profile' if profile != 'final' else
                  'paired_episode_missing' if pairs != x['planned_pairs'] else 'causal_prefix_not_established' if pairs != x['verified_prefixes']
                  else x.get('ratio_reason') or 'scenario_cluster_bootstrap_not_available' if ci is None
                  else 'local_three_cluster_sample_is_descriptive; not an official hypothesis test')
        conclusions.append({'criterion': f'local_{metric}_D_vs_A', 'relation': op, 'threshold': threshold,
                            'estimate': value, 'ci95': ci, 'paired_episodes': pairs, 'planned_pairs': x.get('planned_pairs',0),
                            'route_clusters': x.get('paired_routes',0), 'status': 'undetermined', 'reason': reason})
    return conclusions


def _mode_metrics(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row['mode'],None].append(row)
        groups[row['mode'],row['seed']].append(row)
    output = []
    for (mode,seed), arms in groups.items():
        terminal = [a for a in arms if a['status'] in TERMINAL]
        tried = [a for a in terminal if a.get('native_weights_verified')]
        coverage = len(terminal)
        contact = sum(a['contact'] for a in terminal)
        success = sum(a['success'] for a in terminal)
        values = {'scenario_seed_episodes_planned': len(arms), 'episodes_with_referee_outcome': coverage,
                  'with_contact': contact, 'successful': success, 'native_model_verified_episodes': len(tried),
                  'contact_share_of_terminal_episodes': contact / coverage if coverage else None,
                  'success_share_of_terminal_episodes': success / coverage if coverage else None,
                  **{f'{kind}_contact_episodes': sum(kind in a['collision_types'] for a in terminal) for kind in sorted(_CONTACT_TYPES)}}
        for key in ('protective_ticks','held_ticks','new_plan_ticks','slow_launches','slow_timeouts','slow_busy_ticks',
                    'slow_applied_ticks','worker_joined_ticks','wired_ticks','valid_driver_frames','transport_error_ticks',
                    'veto_nominations','veto_rejections','classified_new_plan_ticks','changed_from_fast_ticks'):
            values[key] = sum(a.get(key,0) for a in arms) if any(a.get('valid_driver_frames',0) for a in arms) else None
        for numerator, denom in [('protective_ticks','valid_driver_frames'),('slow_busy_ticks','worker_joined_ticks'),
                 ('slow_timeouts','slow_launches'),('slow_applied_ticks','slow_launches'),('veto_rejections','veto_nominations'),
                 ('changed_from_fast_ticks','classified_new_plan_ticks')]:
            values[f'{numerator}_per_{denom}'] = values[numerator]/values[denom] if values[denom] else None
        values['slow_launches_per_input_frame_with_complete_worker_coverage'] = (
            values['slow_launches'] / values['valid_driver_frames'] if values['valid_driver_frames']
            and values['wired_ticks'] == values['worker_joined_ticks'] > 0 else None)
        output.append({'mode': mode, 'seed': seed, **values})
    return output


def _csv(path, rows, fields):
    names = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    def cell(value):
        return json.dumps(value, allow_nan=False, sort_keys=True) if isinstance(value, (list, dict, tuple)) else value
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({k: cell(v) for k,v in row.items()} for row in rows)


def analyze(run, output):
    manifest = _read_manifest(run)
    outcomes, traces, episodes, attempts = {}, {}, [], []
    for route, seed, mode in _episodes(manifest):
        key = (route['route_id'], seed, mode)
        root, paths = _try_dirs(run, route, seed, mode)
        outcome = _load_terminal(root, route, seed, mode, paths)
        outcomes[key] = outcome
        trace = _driver_info(outcome, manifest)
        traces[key] = trace
        ep = {'route_id': route['route_id'], 'scenario': route['scenario'], 'seed': seed, 'mode': mode,
              'tuning': route['tuning'], 'conflict_slice': route['conflict_slice']}
        fields = ('status','reason','attempt_count','exit_code','terminal_reason','contact','collision_types','success',
                  'first_contact_frame','progress_m','route_length_m','referee_frames','duration_wall_s')
        episodes.append({**ep, **{k:outcome.get(k) for k in fields}, 'path': outcome['path'].relative_to(run).as_posix(),
                         **_interventions(outcome, trace, mode)})
        attempts.extend({**ep, **{k:r.get(k) for k in fields}, 'path': r['path'].relative_to(run).as_posix()}
                        for r in outcome['attempts'])
    pair_rows = [_pair_row(r, seed, alt, base, outcomes, traces) for r in manifest['routes'] for seed in manifest['seeds']
                 for alt,base in COMPARISONS if alt in manifest['modes'] and base in manifest['modes']]
    paired, by_seed, adjusted = _append_inference(pair_rows, manifest)
    counts = Counter(e['status'] for e in episodes)
    coverage = {'planned': len(episodes), 'with_terminal_referee_outcome': sum(counts[status] for status in TERMINAL),
                **{status: counts[status] for status in ALL_STATUS}, 'attempts': len(attempts),
                'declared_calibration_and_dev_always_excluded_from_holdout': sum(e['tuning'] for e in episodes)}
    result = {'schema_version': 1, 'scope': SCOPE, 'profile': manifest['profile'], 'manifest_sha256': file_sha256(run/'manifest.json'),
              'stand': manifest['stand'], 'planned_seeds': manifest['seeds'], 'coverage': coverage,
              'criteria': _criteria(paired, manifest['profile']), 'paired': paired, 'per_seed': by_seed,
              'mode_metrics': _mode_metrics(episodes), 'secondary_holm_adjusted': adjusted,
              'limits': ['Local Webots lockstep simulation is not Bench2Drive CARLA, 1× load, or public-road evidence.',
                         'Outcomes are paired by named scenario and seed; point estimates are descriptive when prefix or full coverage is missing.',
                         'Scenario-cluster bootstrap resamples whole routes with all preserved repeat seeds. Three related worlds cannot establish population generalization.',
                         'Protective, held and new commands require the next-sensor actuator readback. A command in the final tick does not by itself prove application.']}
    output.mkdir(parents=True, exist_ok=True)
    _csv(output/'episodes.csv', episodes, ('route_id','scenario','seed','mode','status'))
    _csv(output/'attempts.csv', attempts, ('route_id','seed','mode','status'))
    _csv(output/'pairs.csv', pair_rows, ('route_id','seed','comparison','prefix_status'))
    _csv(output/'paired-estimates.csv', paired, ('comparison','endpoint','planned_pairs','matched_pairs'))
    _csv(output/'paired-by-seed.csv', by_seed, ('comparison','endpoint','seed','matched_pairs'))
    _csv(output/'mode-metrics.csv', result['mode_metrics'], ('mode','seed'))
    _csv(output/'criteria.csv', result['criteria'], ('criterion','estimate','ci95','status'))
    (output/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)+'\n', encoding='utf-8')
    lines = ['# Локальная серия Webots', '', f"Профиль `{manifest['profile']}`. Есть исходы "
             f"{coverage['with_terminal_referee_outcome']}/{coverage['planned']}; физические отказы агента: "
             f"{coverage['agent_failure']}, технические: {coverage['technical_failure']}, отсутствуют: {coverage['missing']}.", '',
             'Контакт берём из отдельного журнала судьи. Сравнение команд требует обратного чтения контролов на следующем тике.',
             'Здесь нет официальных результатов Bench2Drive и измерений непрерывной частоты модели.', '', '## Сравнения', '']
    for estimate_row in paired:
        lines.append(f"- {estimate_row['comparison']} / {estimate_row['endpoint']}: "
                     f"{estimate_row['matched_pairs']}/{estimate_row['planned_pairs']} полных пар, "
                     f"префикс подтверждён для {estimate_row['verified_prefixes']}; "
                     f"альтернатива улучшила {estimate_row['pairs_better_alternative']} и ухудшила "
                     f"{estimate_row['pairs_better_base']} исходов.")
    (output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    plan = actions.add_parser('freeze', help='pin split, model and launcher before seeing results')
    launch = actions.add_parser('run', help='resume pending preregistered episodes serially')
    score = actions.add_parser('analyze', help='reproduce local episode, transition and bootstrap tables')
    for action in (plan, launch, score):
        action.add_argument('--run', type=Path, required=True)
    plan.add_argument('--profile', choices=PROFILES, required=True)
    plan.add_argument('--webots-exe', type=Path, required=True)
    plan.add_argument('--proto-root', type=Path, required=True)
    plan.add_argument('--worker-manifest', type=Path)
    plan.add_argument('--python', type=Path, default=Path(sys.executable))
    plan.add_argument('--inventory', type=Path, help='optional preregistered named-world inventory instead of the default split')
    plan.add_argument('--timeout', type=int, default=300, help='wall-clock watchdog per attempted route, seconds')
    plan.add_argument('--port', type=int, default=38125, help='Webots local application port')
    launch.add_argument('--limit', type=int, help='number of new attempted episodes; completed skips do not count')
    launch.add_argument('--retry-technical', action='store_true', help='new attempt only after observed pre-spawn error')
    launch.add_argument('--max-attempts', type=int, default=2)
    score.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        run = args.run.resolve()
        if args.action == 'freeze':
            m = freeze(run,args.profile,args.webots_exe,args.worker_manifest,args.python,args.inventory,args.timeout,args.proto_root,args.port)
            response = {'scope': m['scope'], 'profile': m['profile'], 'manifest': str(run/'manifest.json'),
                        'planned_episodes': m['planned_episodes']}
        elif args.action == 'run':
            response = run_plan(run, args.limit, args.retry_technical, args.max_attempts)
        else:
            summary = analyze(run, args.output or run / 'analysis')
            response = {'coverage': summary['coverage'], 'criteria': summary['criteria']}
        print(json.dumps(response, sort_keys=True, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f'Webots study: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
