"""Offline Webots evidence report. Inputs are evaluator traces, never its ground truth in the model.

Run with `PYTHONPATH=src:scripts/bench2drive python -m scripts.webots.reports`.
Study-specific thresholds are reported only as local observations. Whole-route
chronology, witness telemetry and callback duration are not matched forks,
wall-paced performance or evidence for the official Bench2Drive matrix.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256 as hashlib_sha256
import json
from math import ceil, isclose
from pathlib import Path
from struct import pack

from scripts.bench2drive.study.diagnostics_io import (array, canonical_sha256, enum, file_sha256, flag, fraction, integer,
    keyed_rows, label, number, obj, read_json, read_rows, sha256, versioned, write_json)


SCHEMA_VERSION = 1
_NEW, _REVISED, _HELD, _STOP, _NONE = 'new_plan', 'same_plan_revision', 'held', 'protective', 'none'
_COMMAND_KINDS = (_NEW, _REVISED, _HELD, _STOP, _NONE, 'probe')
_MODES = tuple('ABCD')
_SLOW = ('C', 'D')
_FRAME_LOG = 'MV_FRAME_TRACE'
_REVIEW_LOG = 'MV_REVIEW_TRACE'
_DONE_LOG = 'MV_SLOW_COMPLETION'
_LOAD_LOG = 'MV_LOADED_MODEL'
_AUDIT_REQUESTS = ('usable', 'late_response', 'stale_response', 'rejected', 'worker_error', 'unresolved_completion')
_SLOW_RUNTIME_STATES = ('disabled', 'unavailable', 'launch_unknown', 'not_triggered', 'busy', 'launched',
                        'no_competing_paths', 'frame_budget_exhausted')
_SOURCE_FAULTS = ('source_retired', 'review_expired', 'slow_reply_expired', 'untranslatable_or_expired')


def load_worker(path):
    events = {tag: [] for tag in (_FRAME_LOG, _REVIEW_LOG, _DONE_LOG, _LOAD_LOG)}
    if path.is_file():
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                tag, _, payload = line.partition(' ')
                if tag in events:
                    events[tag].append(obj(json.loads(payload), tag))
    frames, reviews = {}, defaultdict(list)
    for event in events[_FRAME_LOG]:
        key = _worker_key(event)
        if key in frames:
            raise ValueError(f'duplicate worker frame {key[0]} for its wire receipt')
        frames[key] = event
    for event in events[_REVIEW_LOG]:
        reviews[_worker_key(event)].append(event)
    completions = keyed_rows(events[_DONE_LOG], 'request_id')
    return frames, reviews, completions, events[_LOAD_LOG]


def _worker_key(row):
    return (integer(row.get('frame'), 'worker frame'), sha256(row.get('source_sha256'), 'worker source_sha256'))


def summarize_attempt(trace, events, mode, profile=None):
    """Return counts plus joined evidence; never infer timing for an unstamped command."""
    enum(mode, (*_MODES, 'P'), 'study mode')
    native, reviews, completions, loads = events
    for item in [*native.values(), *(ev for records in reviews.values() for ev in records)]:
        if item.get('study_mode') not in (None, mode):
            raise ValueError('worker log belongs to another study mode')
    rows = _frames(trace)
    timing = _timing_profile(profile, rows)
    evidence = {}
    for frame, row in rows.items():
        key = (frame, row.get('wire_sha256'))
        evidence[frame] = {'tick': row, 'fast': native.get(key), 'reviews': reviews.get(key, [])}
    joined_requests = {}
    for item in evidence.values():
        fast = item['fast']
        if fast is None or 'slow_request_id' not in fast or fast.get('trigger') != 'launched':
            continue
        request = label(fast['slow_request_id'], 'slow_request_id')
        if request in joined_requests:
            raise ValueError('a Slow request was attributed to two input frames')
        joined_requests[request] = item
    counts = Counter({x: 0 for x in _COMMAND_KINDS})
    phases = Counter({x: 0 for x in _SLOW_RUNTIME_STATES})
    dispatch = Counter()
    transport_errors, statuses, clock_series = Counter(), Counter(), defaultdict(list)
    command_stamps, slow_executions = [], defaultdict(list)
    admitted_sources, last_bank = set(), -1
    command_evidence = []
    main = timing['main_frames']
    for frame, item in evidence.items():
        observation = item['tick']
        typed = _application(observation, evidence, mode)
        command_evidence.append(typed)
        if frame not in main:
            if typed['new_bank']:
                last_bank = max(last_bank, typed['source_frame_id'])
            continue
        counts[typed['kind']] += 1
        if typed['new_bank'] and typed['applied_ns'] is not None:
            if typed['source_frame_id'] <= last_bank:
                raise ValueError('reused a previous Fast bank as new')
            last_bank = typed['source_frame_id']
            command_stamps.append(typed['applied_ns'])
        if typed['slow_execution'] and typed['source_frame_id'] not in admitted_sources:
            admitted_sources.add(typed['source_frame_id'])
            slow_executions[typed['source_frame_id']].append(typed)
        dispatch[label(observation.get('dispatch') or _inferred_dispatch(observation), 'dispatch')] += 1
        transport = observation.get('transport_status')
        if transport is not None:
            transport_errors[label(transport, 'transport_status')] += 1
        if 'status' in observation:
            statuses[label(observation['status'], 'frame status')] += 1
        phases[_phase(item, mode)] += 1
        _use_clocks(item, typed, clock_series)

    request_rows, usable_before_300 = _slow_stats(main, joined_requests, completions, slow_executions, clock_series)
    slow_states = Counter(r['status'] for r in request_rows)
    # A revision of a still-current bank and an identical previous command
    # cannot count as fresh Fast decisions.
    fast_interval = [b - a for a, b in zip(command_stamps, command_stamps[1:])]
    if any(v <= 0 for v in fast_interval):
        raise ValueError('actuation timestamps for fresh Fast banks must increase')
    clock_series['new_fast_interval_ms'] = [v / 1e6 for v in fast_interval]
    denominators = len(main)
    unknown = phases['launch_unknown'] + timing['missing_main']
    criteria = _criteria(timing, phases, clock_series, denominators, unknown, mode)
    local_counts = {'capture_rows': len(rows), 'main_input_ticks': denominators,
                    'main_input_capture_rows': denominators - timing['missing_main'],
                    'main_worker_bound_rows': sum(evidence.get(f, {}).get('fast') is not None for f in main),
                    'main_physical_actuation_receipts': sum(c['physical_actuator_receipt'] for c in command_evidence
                                                            if c['frame_id'] in main),
                    'main_input_frames_without_wire_dispatch': sum(not e['tick'].get('wire_sha256')
                                                                  for f, e in evidence.items() if f in main),
                    'main_input_ticks_with_unknown_launch_state': unknown,
                    'foreign_worker_frame_receipts': len(set(native) - {(f, item['tick'].get('wire_sha256'))
                                                                       for f, item in evidence.items()}),
                    'foreign_completion_receipts': len(set(completions) - joined_requests.keys()),
                    'new_fast_banks_with_application_time': len(command_stamps),
                    'slow_commands_applied': sum(len(v) for v in slow_executions.values()),
                    'veto_refusals_with_nomination': sum(r['arbiter'] == 'vetoed' for r in request_rows)}
    summary = {'mode': mode, 'scope': 'webots_local_only', 'official_thresholds_status': 'not_applicable',
               'timing_profile': {k: v for k, v in timing.items() if k != 'main_frames'}, 'counts': local_counts,
               'dispatch': dict(dispatch), 'transport_errors': dict(transport_errors), 'frame_status': dict(statuses),
               'commands': dict(counts), 'trigger_dispositions': dict(phases),
               'slow_completion_dispositions': {k: slow_states[k] for k in _AUDIT_REQUESTS},
               'slow_launches_per_all_input_ticks': _with_unknowns(len(request_rows), denominators, unknown),
               'slow_busy_per_all_input_ticks': _with_unknowns(phases['busy'], denominators, unknown),
               'slow_deadline_misses_per_all_input_ticks': _with_unknowns(
                   sum(r['deadline_missed'] is True for r in request_rows), denominators,
                   unknown + sum(r['deadline_missed'] is None for r in request_rows)),
               'slow_stale_per_all_input_ticks': _with_unknowns(slow_states['stale_response'], denominators,
                                                               unknown + slow_states['unresolved_completion']),
               'lockstep_wait_expired_per_all_input_ticks': _with_unknowns(
                   sum(r['lockstep_wait_expired'] for r in request_rows), denominators, unknown),
               'slow_applied_per_all_input_ticks': _with_unknowns(local_counts['slow_commands_applied'], denominators,
                                                                 timing['missing_main']),
               'usable_slow_within_300ms_per_launch': fraction(usable_before_300, len(request_rows)),
               'timing_ms': {key: _quantiles(clock_series[key]) for key in ('capture_to_exchange_open_ms',
                   'capture_to_delivery_ms', 'capture_to_fast_ready_ms', 'capture_to_actuation_ms',
                   'slow_received_inference_ms', 'slow_submission_to_response_ms', 'slow_capture_to_response_ms',
                   'new_fast_interval_ms')},
               'local_threshold_scout': criteria, 'weight_load_receipts': len(loads)}
    return summary, request_rows, command_evidence


def _frames(trace):
    rows = {}
    previous_frame, previous_sim, capture = -1, -1., -1
    for row in trace:
        frame = integer(row.get('frame_id'), 'frame_id', previous_frame + 1)
        sim = number(row.get('sim_time_s'), 'sim_time_s', 0.)
        if sim <= previous_sim:
            raise ValueError('simulator physical time must increase')
        if row.get('capture_ns') is not None:
            capture = integer(row['capture_ns'], 'capture_ns', capture + 1)
        for field in ('wire_sha256', 'observation_sha256'):
            if row.get(field) is not None:
                sha256(row[field], field)
        rows[frame] = row
        previous_frame, previous_sim = frame, sim
    return rows


def _timing_profile(profile, rows):
    profile = {} if profile is None else obj(profile, 'timing profile')
    independent = flag(profile.get('independent_tick', False), 'independent_tick')
    waits = flag(profile.get('wait_for_slow', not independent), 'wait_for_slow')
    hz = number(profile.get('input_hz', 20.), 'input_hz', 1., 200.)
    first = integer(profile.get('first_frame_id', min(rows, default=0)), 'first_frame_id')
    count = integer(profile.get('input_frames', max(rows, default=first-1) - first + 1), 'input_frames')
    warmup = integer(profile.get('warmup_frames', 0), 'warmup_frames')
    if warmup > count or count > 100_000 or any(not first <= f < first + count for f in rows):
        raise ValueError('capture IDs are outside the declared main/warm-up schedule')
    main = set(range(first + warmup, first + count))
    stamps = [r for f, r in rows.items() if f in main]
    missing = len(main) - len(stamps)
    sim_span = stamps[-1]['sim_time_s'] - stamps[0]['sim_time_s'] if stamps else None
    clock_rows = [r for r in stamps if r.get('capture_ns') is not None]
    observed_wall = (clock_rows[-1]['capture_ns'] - clock_rows[0]['capture_ns']) / 1e9 if len(clock_rows) > 1 else None
    main_start, main_end = profile.get('main_start_ns'), profile.get('main_end_ns')
    jitter_ms = None
    evidence = 'lockstep_or_unclassified'
    reasons = ['not_a_declared_independent_schedule']
    if independent:
        main_start = integer(main_start, 'main_start_ns')
        main_end = integer(main_end, 'main_end_ns', main_start + 1)
        period = 1e9 / hz
        schedule_matched = isclose(main_end - main_start, len(main) * period, rel_tol=0., abs_tol=1.)
        max_jitter = number(profile.get('max_capture_jitter_ms', 12.), 'max_capture_jitter_ms', 0., period / 2e6)
        if stamps and len(clock_rows) == len(stamps):
            jitter_ms = max(abs(r['capture_ns'] - (main_start + (r['frame_id'] - first - warmup) * period))
                            for r in stamps) / 1e6
        sim_grid = all(isclose((b['frame_id'] - a['frame_id']) / hz, b['sim_time_s'] - a['sim_time_s'], abs_tol=.0005)
                       for a, b in zip(stamps, stamps[1:]))
        reasons = [reason for condition, reason in ((waits, 'blocked_by_slow'), (missing, 'missing_capture_rows'),
                   (not schedule_matched, 'nominal_schedule_mismatch'), (len(stamps) < 2, 'insufficient_ticks'),
                   (not sim_grid, 'physical_clock_not_on_tick_grid'),
                   (jitter_ms is None or jitter_ms > max_jitter, 'capture_wall_clock_outside_bound')) if condition]
        evidence = 'independent_unqualified' if reasons else 'independent_local_1x'
    return {'qualification': evidence, 'main_frames': main, 'missing_main': missing, 'warmup_frames': warmup,
            'profile_id': profile.get('profile_id'), 'workload_sha256': profile.get('workload_sha256'),
            'device_and_resources': profile.get('resources'), 'input_hz': hz, 'simulation_capture_span_s': sim_span,
            'monotonic_capture_span_s': observed_wall, 'declared_main_duration_wall_s': None if main_start is None
            or main_end is None else (main_end - main_start) / 1e9, 'main_start_ns': main_start,
            'main_end_ns': main_end, 'max_capture_jitter_ms': jitter_ms, 'independent_tick': independent,
            'wait_for_slow': waits, 'qualification_blockers': reasons}


def _application(row, evidence, mode):
    frame = row['frame_id']
    command = obj(row.get('command'), 'command')
    kind = enum(command.get('kind'), _COMMAND_KINDS, 'command.kind')
    origin, claimed_source = command.get('origin'), command.get('source_frame_id')
    source = claimed_source
    if source is not None:
        source = integer(source, 'source_frame_id')
        if source > frame or kind in (_STOP, _NONE):
            raise ValueError('noncausal or inapplicable source frame in actuation')
    if kind == _NEW and source is None:
        source = frame  # Same-frame callback compatibility; never infer actuation time.
    applied = command.get('applied_ns')
    if applied is not None:
        applied = integer(applied, 'command.applied_ns', row.get('capture_ns') or 0)
    values = _control(command.get('values'))
    if (kind == _NONE) != (values is None) or (kind == _NONE and applied is not None):
        raise ValueError('command kind is inconsistent with application evidence')
    item = evidence.get(source, {})
    if origin is not None:
        enum(origin, ('fast', 'slow', 'protective', 'none', 'scripted_probe'), 'command.origin')
    matches, receipts = [], []
    worker = item.get('fast')
    options = [] if worker is None else [('frame', worker)]
    options.extend(('review', e) for e in item.get('reviews', ()) if e.get('review_status') == 'authority_offered')
    for channel, receipt in options:
        if kind in (_NEW, _REVISED) and receipt.get('status') == 'candidate' and receipt.get('control') is not None:
            lease = receipt.get('lease') or {}
            if values == _control(receipt['control'], worker=True):
                selected = receipt.get('selected_id')
                is_slow = channel == 'review' or receipt.get('slow_disposition') == 'applied'
                expiry = _seconds_ns(lease.get('expires_s', receipt.get('expires_s')))
                if not is_slow or (applied is not None and expiry is not None and applied < expiry):
                    matches.append(('slow' if is_slow else 'fast', selected))
                    receipts.append(receipt)
            if lease and values == _control(lease.get('control'), worker=True):
                matches.append(('fast', lease.get('selected_id')))
                receipts.append(receipt)
    verdicts = set(matches)
    bound = next(iter(verdicts)) if len(verdicts) == 1 else None
    if bound is not None and origin in ('fast', 'slow') and origin != bound[0]:
        bound = None
    bank = worker is not None and worker.get('fast_candidates_sha256') and worker.get('fast_choice_id')
    if bank:
        sha256(worker['fast_candidates_sha256'], 'fast_candidates_sha256')
    actuator = _physical_application(row)
    return {'frame_id': frame, 'kind': kind, 'values': command.get('values'), 'source_frame_id': source, 'applied_ns': applied,
            'verified_origin': None if bound is None else bound[0], 'selected_id': None if bound is None else bound[1],
            'new_bank': bool(kind == _NEW and claimed_source is not None and bank and bound and actuator),
            'slow_execution': bool(mode in _SLOW and claimed_source is not None and bank and bound and actuator
                                   and bound[0] == 'slow' and bound[1] is not None and bound[1] != worker['fast_choice_id']),
                'physical_actuator_receipt': actuator,
            'worker_explanation': receipts[-1].get('explanation') if bound is not None and receipts else None}


def _control(value, *, worker=False):
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError('control must be a three-element array')
    throttle, brake, steer = ((value[1], value[2], value[0]) if worker else value)
    vals = (number(throttle, 'throttle', 0., 1.), number(brake, 'brake', 0., 1.), number(steer, 'steer', -1., 1.))
    return pack('<fff', *vals)  # Match the float32 wire; not an arbitrary loose tolerance.


def _physical_application(row):
    applied, readback, later = (row.get(k) for k in ('actuator', 'actuator_readback', 'next_sensor'))
    if not all(isinstance(v, dict) for v in (applied, readback, later)) or row.get('command_applied') is not True:
        return False
    if later.get('frame_id') != row.get('frame_id') + 1:
        return False
    try:
        return all(isclose(number(applied[k], f'actuator.{k}'), number(readback[k], f'actual actuator.{k}'),
                           rel_tol=0., abs_tol=1e-8) for k in ('throttle', 'brake', 'steer_rad', 'gear'))
    except (ValueError, KeyError):
        return False


def _phase(item, mode):
    if mode not in _SLOW:
        return 'disabled'
    tick, worker = item['tick'], item['fast']
    if worker is None:
        return 'launch_unknown' if tick.get('wire_sha256') or tick.get('dispatch') == 'submitted' else 'unavailable'
    phase = worker.get('trigger')
    if phase == 'launched' and not worker.get('slow_request_id'):
        return 'launch_unknown'
    if phase in (None, 'disabled') and worker.get('fast_ready_s') is None:
        return 'unavailable'
    return phase if phase in _SLOW_RUNTIME_STATES and phase != 'disabled' else 'launch_unknown'


def _inferred_dispatch(row):
    return 'bound_wire_receipt' if row.get('wire_sha256') else 'unattributed_no_wire'


def _seconds_ns(value):
    return None if value is None else round(number(value, 'worker monotonic seconds', 0.) * 1e9)


def _use_clocks(item, command, series):
    tick, fast = item['tick'], item['fast'] or {}
    capture = tick.get('capture_ns')
    wire = tick.get('wire_exchange_ns')
    opened = wire.get('opened', wire.get('opened_ns')) if isinstance(wire, dict) else wire
    delivery = _seconds_ns(fast.get('worker_received_s'))
    ready = _seconds_ns(fast.get('fast_ready_s'))
    for out, start, end in (('capture_to_exchange_open_ms', capture, opened), ('capture_to_delivery_ms', capture, delivery),
                            ('capture_to_fast_ready_ms', capture, ready), ('capture_to_actuation_ms', capture,
                                                                            command['applied_ns'])):
        if start is not None and end is not None:
            if end < start:
                raise ValueError(f'{out}: clock runs backwards')
            series[out].append((end - start) / 1e6)


def _slow_stats(main, requests, completions, executions, series):
    rows, usable_before_300 = [], 0
    for req, item in requests.items():
        fast, tick, reviews = item['fast'], item['tick'], item['reviews']
        if tick['frame_id'] not in main:
            continue
        relevant = [e for e in (fast, *reviews) if e.get('slow_request_id') == req]
        result = next((e for e in reversed(relevant) if e.get('slow_finished_s') is not None), None)
        completion = completions.get(req, {})
        started = _seconds_ns(completion.get('start_s', None if result is None else result.get('slow_start_s')))
        ended = _seconds_ns(completion.get('end_s', None if result is None else result.get('slow_finished_s')))
        deadline = _seconds_ns(fast.get('slow_deadline_s'))
        submitted = _seconds_ns(fast.get('slow_submitted_s'))
        terminal = [e.get('review_status', e.get('worker_status')) for e in (fast, *reviews)]
        status, arbiter = 'unresolved_completion', 'not_evaluated'
        existing_timeout = 'review_expired' in terminal
        missed = None if ended is None or deadline is None else ended > deadline
        if existing_timeout:
            missed = True
        if completion.get('status') in ('error', 'cancelled') or any(s == 'worker_error' for s in terminal):
            status = 'worker_error'
        if started is not None and ended is not None and started <= ended and deadline is not None:
            if submitted is not None and max(0, submitted - started) > 2_000:
                raise ValueError('Slow model appears to start before submission')
            response = (ended - started) / 1e6
            series['slow_received_inference_ms'].append(response)
            if submitted is not None:
                series['slow_submission_to_response_ms'].append((ended - submitted) / 1e6)
            if tick.get('capture_ns') is not None:
                series['slow_capture_to_response_ms'].append((ended - tick['capture_ns']) / 1e6)
            if ended > deadline:
                status = 'late_response'
            elif any(s in _SOURCE_FAULTS for s in terminal) and not executions.get(tick['frame_id']):
                status = 'stale_response'
            elif result is not None and result.get('slow_result') is not None:
                status = 'usable'
                proposed = result.get('slow_proposed_id')
                veto = result.get('safety_veto')
                arbiter = ('applied' if executions.get(tick['frame_id']) else 'vetoed' if proposed and veto and veto != 'applied'
                           else 'not_applied')
                usable_before_300 += submitted is not None and ended - submitted <= 300_000_000
            else:
                # The completion logger alone does not establish that the
                # result retained authority for its source and was evaluated.
                status = 'rejected' if result is not None else 'unresolved_completion'
        elif any(s in _SOURCE_FAULTS for s in terminal):
            status = 'stale_response' if ended is not None else 'unresolved_completion'
        if arbiter != 'applied' and executions.get(tick['frame_id']):
            raise ValueError('verified applied Slow command has no usable same-frame runtime receipt')
        rows.append({'frame_id': tick['frame_id'], 'request_id': req, 'submitted_ns': submitted, 'start_ns': started,
                     'end_ns': ended, 'deadline_ns': deadline, 'deadline_missed': missed, 'status': status, 'arbiter': arbiter,
                'lockstep_wait_expired': 'slow_wait_expired' in terminal,
                'completion_status': completion.get('status'), 'source_dispositions': terminal})
    return rows, usable_before_300


def _quantiles(values):
    values = sorted(values)
    n = len(values)
    return {'samples': n, **{f'p{p}': values[ceil(n*p/100)-1] if n else None for p in (50, 95, 99)}}


def _with_unknowns(numerator, denominator, unknown):
    return {**fraction(numerator, denominator), 'unknown': unknown,
            **({'fraction': None, 'lower_bound': numerator/denominator,
                'upper_bound': min(1., (numerator + unknown)/denominator)} if unknown and denominator else {})}


def _criteria(timing, phases, series, count, unknown, mode):
    local = timing['qualification'] == 'independent_local_1x'
    measures = [('slow_received_inference_p95_ms', _quantiles(series['slow_received_inference_ms'])['p95'], 300.),
                ('slow_launch_fraction', phases['launched'] / count if count and not unknown else None, .15),
                ('new_fast_interval_p95_ms', _quantiles(series['new_fast_interval_ms'])['p95'], 100.)]
    return {name: {'value': value, 'upper_limit': limit,
                   'status': 'not_applicable' if name.startswith('slow_') and mode not in _SLOW
                   else 'not_1x' if not local else 'insufficient_data' if value is None
                   else 'met_locally' if value <= limit else 'not_met_locally'} for name, value, limit in measures}


def referee_rows(path):
    return _frames(read_rows(path)) if path.is_file() else {}


def _read_attempt(path, mode=None):
    manifest_path = path / 'attempt.json'
    identity = read_json(manifest_path) if manifest_path.is_file() else {}
    if not identity and (path / 'start.json').is_file():
        startup = read_json(path / 'start.json')
        identity = {k: startup[k] for k in ('mode', 'route_id', 'scenario', 'seed', 'attempt') if k in startup}
    actual_mode = identity.get('mode', mode)
    if mode is not None and actual_mode != mode:
        raise ValueError(f'{path}: wrong mode in attempt.json')
    for name in ('trace.jsonl', 'worker.log', 'referee.jsonl', 'images.jsonl', 'timing-profile.json'):
        digest = identity.get('artifacts', {}).get(name)
        if digest is not None and sha256(digest, 'artifact checksum') != file_sha256(path / name):
            raise ValueError(f'{path.name}: attempt artifact has been modified: {name}')
    timing_path = path / 'timing-profile.json'
    timing = read_json(timing_path) if timing_path.is_file() else None
    trace = list(read_rows(path / 'trace.jsonl')) if (path / 'trace.jsonl').is_file() else []
    actual_mode = enum(actual_mode or (timing or {}).get('mode'), (*_MODES, 'P'), 'attempt mode')
    return identity, actual_mode, trace, load_worker(path / 'worker.log'), timing


def runtime(attempts):
    arms, detail = [], []
    for path in attempts:
        identity, mode, trace, events, timing = _read_attempt(path)
        summary, calls, commands = summarize_attempt(trace, events, mode, timing)
        prefix = {k: identity.get(k) for k in ('route_id', 'scenario', 'seed', 'attempt', 'status')}
        arms.append({**prefix, **summary})
        detail.append({'identity': {**prefix, 'mode': mode}, 'request_rows': calls, 'command_rows': commands})
    return {'schema_version': SCHEMA_VERSION, 'scope': 'webots_local_only', 'arms': arms,
               'a_d_timing_pairs': _timing_pairs(arms)}, detail


def _timing_pairs(arms):
    results = []
    groups = defaultdict(list)
    for arm in arms:
        profile = arm['timing_profile']
        identity = (arm.get('route_id'), arm.get('scenario'), arm.get('seed'), profile['profile_id'],
                    profile['workload_sha256'])
        groups[identity].append(arm)
    for identity, available in groups.items():
        fast = [r for r in available if r['mode'] == 'A']
        hybrid = [r for r in available if r['mode'] == 'D']
        same = bool(all(identity[3:]) and len(fast) == len(hybrid) == 1 and
                    fast[0]['counts']['main_input_ticks'] == hybrid[0]['counts']['main_input_ticks'] and
                    fast[0]['timing_profile']['input_hz'] == hybrid[0]['timing_profile']['input_hz'] and
                    fast[0]['timing_profile']['warmup_frames'] == hybrid[0]['timing_profile']['warmup_frames'] and
                    fast[0]['timing_profile']['qualification'] == hybrid[0]['timing_profile']['qualification']
                    == 'independent_local_1x')
        results.append({'route_id': identity[0], 'seed': identity[2], 'profile_id': identity[3],
                        'same_qualifying_local_load': same, 'fast_attempts': len(fast), 'hybrid_attempts': len(hybrid),
                        'official_timing_valid': False})
    return results


def freeze_trigger_sample(config):
    """Freeze frame IDs before reading referee outcomes or selecting fork branches."""
    config = versioned(config)
    sources = array(config.get('attempt_sources'), 'attempt_sources')
    targets = array(config.get('frames'), 'frames')
    if not sources or not targets or len(set(targets)) != len(targets):
        raise ValueError('declare distinct frames and at least one A source')
    stride = integer(config.get('periodic_stride_ticks'), 'periodic_stride_ticks', 1)
    phase = integer(config.get('periodic_phase_ticks'), 'periodic_phase_ticks')
    threshold = number(config.get('occluded_ratio_threshold'), 'occluded_ratio_threshold', 0., 1.)
    corridor_rule = label(config.get('corridor_rule'), 'corridor_rule')
    corridor_digest = sha256(config.get('corridor_spec_sha256'), 'corridor_spec_sha256')
    gap = number(config.get('max_periodic_rate_gap'), 'max_periodic_rate_gap', 0., 1.)
    protocol = {'schema_version': 1, 'scope': 'diagnostic', 'evidence': 'webots_local_only', 'horizon_s': 2.5,
                'windows': [], 'periodic_stride_ticks': stride, 'periodic_phase_ticks': phase,
                'occluded_ratio_threshold': threshold, 'corridor_rule': corridor_rule,
                'corridor_spec_sha256': corridor_digest, 'max_periodic_rate_gap': gap,
                'planned_selection_config_sha256': canonical_sha256(config)}
    provided = []
    for spec in sources:
        a = Path(label(spec.get('path'), 'A attempt path'))
        route = label(spec.get('route_id'), 'route_id')
        seed = integer(spec.get('seed'), 'seed')
        key = label(spec.get('attempt_key'), 'attempt_key')
        _identity, _mode, frames, events, _timing = _read_attempt(a, 'A')
        rows = _frames(frames)
        for n in targets:
            frame = integer(n, 'selected frame')
            tick = rows.get(frame, {})
            worker = events[0].get((frame, tick.get('wire_sha256')), {})
            name = f'{route}/seed{seed}/f{frame}'
            sentinel = canonical_sha256(['unavailable', name])
            protocol['windows'].append({'window_id': name, 'route_id': route, 'seed': seed,
                 'episode_tick': frame, 'frame_id': frame, 'observation_sha256': tick.get('observation_sha256') or sentinel,
                 'fast_candidates_sha256': worker.get('fast_candidates_sha256') or sentinel,
                 'fast_choice_id': worker.get('fast_choice_id') or 'unrecorded'})
            provided.append({'window_id': name, 'attempt_key': key})
    return protocol, provided, sources


def trigger_inputs(protocol, rows, attempt_files, forks):
    """Produce geometry-only challenge inputs; never substitute a normal future for a fork label."""
    sealed = versioned(protocol)
    planned_attempts = keyed_rows(array(attempt_files, 'planned attempts'), 'attempt_key')
    sources = {}
    for key, entry in planned_attempts.items():
        path = Path(label(entry.get('path'), 'attempt path'))
        identity, _mode, frames, events, _timing = _read_attempt(path, 'A')
        if any(identity.get(k) is not None and identity[k] != entry[k] for k in ('route_id', 'seed')):
            raise ValueError('trigger attempt belongs to a different route/seed')
        sources[key] = (path, _frames(frames), events[0], referee_rows(path / 'referee.jsonl'))
    fork_by_window = keyed_rows(forks, 'window_id')
    supplied = keyed_rows(rows, 'window_id')
    windows = keyed_rows(array(sealed.get('windows'), 'windows'), 'window_id')
    if not fork_by_window.keys() <= windows.keys() or not supplied.keys() <= windows.keys():
        raise ValueError('evidence exists outside the preregistered trigger sample')
    inputs, receipt_status = [], {}
    for key, planned in windows.items():
        prefix = _decision_prefix(planned)
        src = supplied.get(key)
        arm = None if src is None else sources.get(src.get('attempt_key'))
        if arm is None:
            receipt_status[key] = 'missing_fast_evidence'
            continue
        _path, frames, worker, ref = arm
        frame_id = planned['frame_id']
        tick, ref_tick = frames.get(frame_id), ref.get(frame_id)
        if tick is None:
            receipt_status[key] = 'missing_frozen_frame'
            continue
        fast = worker.get((frame_id, tick.get('wire_sha256')))
        if (fast is None or tick.get('observation_sha256') != prefix['observation_sha256']
                or fast.get('fast_candidates_sha256') != prefix['fast_candidates_sha256']
                or fast.get('fast_choice_id') != planned.get('fast_choice_id')):
            receipt_status[key] = 'frozen_frame_or_bank_mismatch'
            continue
        state = None if not _same_tick(tick, ref_tick) else _state_digest(ref_tick)
        # Control presence and object contacts after this tick are not enough.
        # Meter all available predictions; unknown labels remain unscored.
        item = {'window_id': key, **prefix, 'decision_state_sha256': state or canonical_sha256(['unavailable', key])}
        if 'fast_contact_time_s' in fast:
            item['fast_contact_time_s'] = fast['fast_contact_time_s']
        if fast.get('corridor_cells') and fast.get('occluded_cells') is not None:
            item.update(occluded_cells=fast['occluded_cells'], corridor_cells=fast['corridor_cells'])
        receipt_status[key] = 'missing_matched_fork'
        bundle = fork_by_window.get(key)
        if state is not None and bundle is not None:
            try:
                item.update(_checked_bundle(planned, state, bundle))
                receipt_status[key] = 'fork_receipts_read'
            except (OSError, ValueError, KeyError) as exc:
                receipt_status[key] = f'fork_evidence_rejected: {exc}'
        inputs.append(item)
    return inputs, receipt_status


def _decision_prefix(row):
    return {'route_id': label(row.get('route_id'), 'route_id'), 'seed': integer(row.get('seed'), 'seed'),
            'frame_id': integer(row.get('frame_id'), 'frame_id'),
            'observation_sha256': sha256(row.get('observation_sha256'), 'observation_sha256'),
            'fast_candidates_sha256': sha256(row.get('fast_candidates_sha256'), 'fast_candidates_sha256')}


def _same_tick(tick, referee):
    return referee is not None and tick['frame_id'] == referee['frame_id'] and isclose(
        tick['sim_time_s'], referee['sim_time_s'], rel_tol=0., abs_tol=.000001)


def _state_digest(tick):
    ego = obj(tick.get('ego'), 'referee ego state')
    states = []
    for key in ('position_enu_m', 'rotation_enu', 'velocity_enu'):
        value = ego.get(key)
        if value is None:
            return None
        states.append(array(value, f'ego.{key}'))
    actors = sorted(array(tick.get('actors'), 'referee actors'), key=lambda x: x['actor_id'])
    if len({a['actor_id'] for a in actors}) != len(actors):
        raise ValueError('duplicate ground-truth actor')
    for actor in actors:
        states.append([actor['actor_id'], *[actor.get(k) for k in ('position_enu_m','rotation_enu','velocity_enu')]])
    # Referee internal deterministic state must also be frozen for matched replays.
    checkpoint = tick.get('scenario_state')
    if checkpoint is None or any(None in actor[1:] for actor in states[3:]):
        return None
    return canonical_sha256([tick['frame_id'], checkpoint, states])


def _checked_bundle(window, source_state, bundle):
    baseline = label(window.get('fast_choice_id'), 'fast_choice_id')
    alternative = label(bundle.get('alternative_id'), 'alternative_id')
    if baseline == alternative:
        raise ValueError('same candidate supplied in both replay arms')
    paths = [Path(label(bundle.get(k), k)) for k in ('fast_attempt', 'alternative_attempt')]
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError('a nominal route is not both counterfactual branches')
    return {'alternative_id': alternative, 'fast_replay': _check_fork(paths[0], window, source_state, baseline),
            'alternative_replay': _check_fork(paths[1], window, source_state, alternative)}


def _check_fork(attempt, window, source_state, candidate):
    """Check a real 20 Hz replay's state, active target, physical tracing and collisions."""
    prefix = _decision_prefix(window)
    qualification = {**prefix, 'applied_trajectory_id': candidate, 'initial_state_sha256': source_state,
                     'requested_control_followed': False, 'complete': False, 'covered_s': 0.}
    identity, mode, trace, events, _ = _read_attempt(attempt)
    if identity.get('seed') != prefix['seed'] or identity.get('route_id') != prefix['route_id']:
        raise ValueError('fork route/seed mismatch')
    frame = prefix['frame_id']
    ticks = _frames(trace)
    ref = referee_rows(attempt / 'referee.jsonl')
    origin = ref.get(frame)
    replay_state = None if origin is None else _state_digest(origin)
    if replay_state is None:
        return None
    qualification['initial_state_sha256'] = replay_state
    if replay_state != source_state:
        return qualification  # `study.diagnostics_trigger` counts state mismatches separately.
    evidence = {k: {'tick': v, 'fast': events[0].get((k, v.get('wire_sha256'))),
                    'reviews': events[1].get((k, v.get('wire_sha256')), [])} for k, v in ticks.items()}
    start = evidence.get(frame, {})
    bank = start.get('fast') or {}
    if start.get('tick', {}).get('observation_sha256') != prefix['observation_sha256'] \
            or bank.get('fast_candidates_sha256') != prefix['fast_candidates_sha256']:
        qualification['observation_sha256'] = '0' * 64
        return qualification  # A visible coverage loss, not an outcome.
    positions = [f for f in range(frame, frame + 51) if f in ticks and _same_tick(ticks[f], ref.get(f))]
    if len(positions) != 51 or not all(isclose((i-frame)*.05, ref[i]['sim_time_s'] - origin['sim_time_s'],
                                               rel_tol=0., abs_tol=.000001) for i in positions):
        return qualification
    first = _application(ticks[frame], evidence, mode)
    execution = [ticks[f].get('fork_execution') for f in positions[:-1]]
    if (not first['physical_actuator_receipt'] or first['selected_id'] != candidate or
            not all(isinstance(control, dict) and control.get('candidate_id') == candidate and
                    control.get('source_frame_id') == frame and flag(control.get('tracking_verified'), 'tracking_verified')
                    and ticks[i].get('command_applied') is True for i, control in zip(positions, execution))):
        return qualification
    clearances = [number(actor['clearance_m'], 'actor clearance') for i in positions for actor in ref[i]['actors']]
    if not clearances:
        return qualification
    qualification.update(requested_control_followed=True, complete=True, covered_s=2.5,
                         contact=any(ref[i]['contacts'] for i in positions), min_clearance_m=min(clearances))
    return qualification


def build_audit(selection, output):
    """Export only preregistered real frames; unresolved strata remain declared."""
    from scripts.bench2drive.study.diagnostics_audit import STRATA, build_audit_kit

    declared = versioned(selection)
    planned = keyed_rows(array(declared.get('windows'), 'windows'), 'window_id')
    strata = {item.get('stratum') for item in planned.values()}
    if strata != set(STRATA):
        raise ValueError('audit inventory must declare all six strata even if some have no candidate')
    raw = output / 'raw-camera-frames'
    output.mkdir()
    raw.mkdir()
    cards, missing, attempts = [], {}, {}
    for window, plan in planned.items():
        path = plan.get('attempt')
        if path is None:
            missing[window] = 'no_prespecified_evidence'
            continue
        path = Path(label(path, 'attempt path'))
        if path not in attempts:
            attempts[path] = _audit_attempt(path)
        try:
            card = _audit_card(window, plan, attempts[path], path, raw)
        except (OSError, KeyError, ValueError) as exc:
            missing[window] = f'evidence_rejected: {exc}'
        else:
            cards.append(card)
    protocol = {'schema_version': 1, 'scope': 'diagnostic', 'blind_seed': integer(declared.get('blind_seed'), 'blind_seed'),
                'windows': [{'window_id': name, 'stratum': w['stratum']} for name, w in planned.items()]}
    write_json(output / 'selection.json', declared)
    try:
        kit = build_audit_kit(protocol, cards, raw, output / 'audit-packet')
    except Exception:
        # A partial directory is diagnostic evidence; no positive kit status until packet construction finishes.
        write_json(output / 'packet-status.json', {'state': 'packet_build_failed', 'missing': missing})
        raise
    result = {'scope': 'webots_local_direct_unannotated_cameras', **kit, 'receipt_status_missing': missing,
              'manual_ratings': 0, 'model_explanation_quality_claimed': False}
    write_json(output / 'packet-status.json', result)
    return result


def _audit_attempt(path):
    identity, mode, trace, events, _timing = _read_attempt(path)
    frames = _frames(trace)
    evidence = {k: {'tick': v, 'fast': events[0].get((k, v.get('wire_sha256'))),
                    'reviews': events[1].get((k, v.get('wire_sha256')), []),
                    'completion': events[2].get((events[0].get((k, v.get('wire_sha256'))) or {}).get('slow_request_id'))}
                for k, v in frames.items()}
    assets = defaultdict(list)
    image_log = path / 'images.jsonl'
    if image_log.is_file():
        for sidecar in read_rows(image_log):
            frame = integer(sidecar.get('frame_id'), 'image.frame_id')
            if frame in frames:
                assets[frame].append(sidecar)
    return identity, mode, evidence, assets, referee_rows(path / 'referee.jsonl')


def _audit_card(key, plan, attempt, path, raw):
    _identity, mode, evidence, assets, referee = attempt
    chosen = integer(plan.get('frame_id'), 'frame_id')
    item = evidence[chosen]
    current = item['tick']
    cmd = _application(current, evidence, mode)
    terminal_claim = enum(plan.get('stratum'), ('contact', 'safe_pass', 'successful_intervention', 'false_alarm',
                                               'late_reply', 'no_explanation'), 'stratum')
    digest = current['observation_sha256']
    if plan.get('observation_sha256') is not None and digest != plan['observation_sha256']:
        raise ValueError('prespecified audit capture differs')
    fast = item['fast'] or {}
    source = evidence.get(cmd['source_frame_id'], {}).get('fast') or {}
    proposal = next((e for e in reversed((fast, *item['reviews'])) if e.get('explanation')), {})
    if terminal_claim == 'no_explanation' and proposal:
        raise ValueError('source actually contains an explanation')
    if terminal_claim == 'late_reply' and not _late_audit_reply(fast, item['reviews'], item.get('completion'), mode):
        raise ValueError('late/expired response not verified')
    if terminal_claim in ('successful_intervention', 'false_alarm'):
        # Path intervention, correctness and false alarm are causal labels.
        # Require a fully validated external fork summary before selecting them.
        raise ValueError('causal stratum needs checked branch evidence, not an ordinary route')
    ref = referee.get(chosen)
    if not _same_tick(current, ref):
        raise ValueError('matched referee evidence is absent at the camera capture')
    ref, horizon = ref or {}, plan.get('contact_window_end_frame', chosen)
    if terminal_claim == 'contact':
        if type(horizon) is not int or not chosen <= horizon <= chosen + 50:
            raise ValueError('prespecified contact window is out of bounds')
        if not any(r.get('contacts') for f, r in referee.items() if chosen <= f <= horizon):
            raise ValueError('actual within-window contact not observed by referee')
    if terminal_claim == 'safe_pass':
        final = list(referee.values())[-1]
        if final.get('terminal_status') != 'goal' or any(r.get('contacts') for r in referee.values()):
            raise ValueError('referee did not record a completed contact-free route')
    candidates = [c.get('candidate_id') for c in source.get('candidate_poses', fast.get('candidate_poses', ()))
                  if isinstance(c, dict) and c.get('candidate_id') is not None]
    if not candidates and mode == 'P' and current.get('status') == 'scripted_probe':
        candidates = [label(current['command'].get('id'), 'scripted probe path')]
        cmd['selected_id'] = candidates[0]
    if not candidates:
        candidates = [x for x in (source.get('fast_choice_id', fast.get('fast_choice_id')), cmd['selected_id']) if x]
    if not candidates:
        raise ValueError('no attributable Fast candidates in audit window')
    selected = cmd['selected_id']
    if cmd['values'] is None or cmd['applied_ns'] is None or not cmd['physical_actuator_receipt']:
        raise ValueError('actual applied command not witnessed')
    if not selected and cmd['kind'] != _STOP:
        raise ValueError('applied trajectory cannot be identified for this card')
    images = []
    frames = [chosen, *array(plan.get('context_frames', []), 'context_frames')]
    for frame_index in dict.fromkeys(frames):
        linked = evidence[integer(frame_index, 'context frame')]['tick']
        for asset in assets.get(frame_index, []):
            images.append(_copy_asset(path, raw, linked, current, asset))
    if not images or not assets.get(chosen):
        raise ValueError('no model-sensor images at the selected camera tick')
    mentions = proposal.get('mentioned_object_ids', [])
    explanation = None if not proposal else {'text': label(proposal.get('explanation'), 'model explanation'),
                'finished_ns': _seconds_ns(proposal.get('slow_finished_s')), 'mentioned_object_ids': mentions,
                'claims': proposal.get('explanation_claims', [])}
    # Evaluator object presence is not visual detection. Only include structured
    # sensor-linked visibility if provided; do not generate verifiable claims.
    objects = [{'object_id': o['actor_id'], 'label': o['type'],
                # This field is not exported. Filter unverifiable claims below.
                'seen_in_observation': o.get('seen_in_observation') is True,
                'control_contact': None, 'control_min_clearance_m': None} for o in ref.get('actors', [])]
    if explanation is not None and not all(type(o.get('seen_in_observation')) is bool for o in ref.get('actors', [])):
        explanation['claims'] = [{**c, 'check': 'none'} if c.get('check') == 'object_observed' else c
                                 for c in explanation['claims']]
    deadline = _seconds_ns(fast.get('slow_deadline_s')) or cmd['applied_ns']
    throttle, brake, steer = cmd['values']
    if cmd['kind'] == _STOP:
        applied = current.get('actuator_readback') or {}
        throttle, brake = applied.get('throttle'), applied.get('brake')
        requested = current.get('actuator') or {}
        theta = applied.get('steer_rad')
        if theta == requested.get('steer_rad') == 0.:
            steer = 0.
        elif steer != 0. and theta == 0.:
            raise ValueError('protective steering readback inconsistent with requested motion')
    actual_command = 'protective' if cmd['kind'] == _STOP else 'held' if cmd['kind'] == _HELD else 'trajectory'
    return {'window_id': key, 'images_checked_mode_free': True, 'frames': images,
            'trajectory_ids': list(dict.fromkeys([*candidates, *([selected] if selected else [])])), 'objects': objects,
            'risk': fast.get('reported_risk'), 'control_horizon_verified': False, 'decision_ns': current['capture_ns'],
            'deadline_ns': deadline, 'command': {'kind': actual_command, 'trajectory_id': selected,
                'applied_ns': cmd['applied_ns'], 'steer': steer, 'throttle': throttle, 'brake': brake},
            'explanation': explanation}


def _late_audit_reply(fast, reviews, completion, mode):
    if any(e.get('worker_status') in _SOURCE_FAULTS or e.get('review_status') in _SOURCE_FAULTS for e in (fast,*reviews)):
        return True
    if (completion is None or fast.get('study_mode')!=mode or fast.get('trigger')!='launched'
            or completion.get('status')!='returned' or completion.get('request_id')!=fast.get('slow_request_id')):
        return False
    ended=_seconds_ns(completion.get('end_s'))
    cutoff=_seconds_ns(fast.get('slow_deadline_s'))
    return ended is not None and cutoff is not None and ended>cutoff


def _copy_asset(attempt, target, tick, decision, asset):
    name = label(asset.get('camera'), 'camera')
    if (asset.get('unannotated') is not True or asset.get('observation_sha256') != tick.get('observation_sha256')
            or asset.get('camera_sha256') != (tick.get('camera_sha256') or {}).get(name)):
        raise ValueError('camera sidecar is not bound to the selected raw observation')
    source = (attempt / label(asset.get('path'), 'camera image path')).resolve(strict=True)
    if not source.is_relative_to(attempt.resolve()) or source.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
        raise ValueError('camera image must be PNG/JPEG under its attempt root')
    with source.open('rb') as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    checksum = sha256(asset.get('sha256'), 'camera image SHA')
    if not raw or len(raw) > 16 * 1024 * 1024 or hashlib_sha256(raw).hexdigest() != checksum:
        raise ValueError('image bytes not bound to the source sidecar')
    destination = target / f'{checksum}{source.suffix.lower()}'
    if not destination.exists():
        with destination.open('xb') as stream:
            stream.write(raw)
    return {'path': destination.name, 'sha256': checksum, 'camera': name,
            'relative_time_s': tick['sim_time_s'] - decision['sim_time_s']}


def main(argv=None):
    from scripts.bench2drive.study.diagnostics_trigger import trigger_report

    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest='operation', required=True)
    by_run = sub.add_parser('runtime', help='join Webots captures, actual commands and Slow receipts')
    by_run.add_argument('attempts', nargs='+', type=Path)
    by_run.add_argument('--output', type=Path, required=True, help='new output directory')
    trigger = sub.add_parser('trigger', help='score frozen Webots decisions and checked counterfactual branches')
    for name in ('protocol', 'window-sources', 'attempt-sources', 'output'):
        trigger.add_argument(f'--{name}', type=Path, required=True)
    trigger.add_argument('--fork-sources', type=Path)
    freeze = sub.add_parser('freeze-trigger', help='seal selected Fast receipt identities without reading future outcomes')
    freeze.add_argument('--config', type=Path, required=True)
    freeze.add_argument('--output', type=Path, required=True)
    audit = sub.add_parser('audit', help='create blind reviewer packet from actual saved camera images')
    audit.add_argument('--selection', type=Path, required=True)
    audit.add_argument('--output', type=Path, required=True)
    args = root.parse_args(argv)
    try:
        if args.operation == 'runtime':
            summary, details = runtime(args.attempts)
            args.output.mkdir()
            write_json(args.output / 'runtime-summary.json', summary)
            write_json(args.output / 'runtime-receipts.json', details)
        elif args.operation == 'freeze-trigger':
            protocol, bindings, attempts = freeze_trigger_sample(read_json(args.config))
            trigger_report(protocol, [])
            args.output.mkdir()
            write_json(args.output / 'protocol.json', protocol)
            write_json(args.output / 'attempt-sources.json', attempts)
            with (args.output / 'window-sources.jsonl').open('x', encoding='utf-8') as stream:
                for row in bindings:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        elif args.operation == 'trigger':
            protocol = read_json(args.protocol)
            forks = [] if args.fork_sources is None else list(read_rows(args.fork_sources))
            inputs, status = trigger_inputs(protocol, read_rows(args.window_sources), read_json(args.attempt_sources), forks)
            report = trigger_report(protocol, inputs)
            args.output.mkdir()
            with (args.output / 'verified-windows.jsonl').open('x', encoding='utf-8') as stream:
                for row in inputs:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            write_json(args.output / 'trigger-report.json', {**report, 'receipt_status': status})
        else:
            build_audit(read_json(args.selection), args.output)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        root.exit(2, f'webots reports: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
