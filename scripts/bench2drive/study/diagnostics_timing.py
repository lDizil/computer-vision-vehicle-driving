"""Summarize an independent wall-clock capture/actuation trace, not evaluator time."""

from collections import Counter
from math import ceil, isclose

from .diagnostics_io import enum, flag, fraction, integer, label, number, obj, optional, sha256, versioned


_NS_PER_S = 1_000_000_000
_NS_PER_MS = 1_000_000
_TRIGGERS = ('disabled', 'not_triggered', 'visibility_cooldown', 'overlap_cooldown', 'busy', 'launched', 'unavailable')
_SLOW_STATES = ('usable', 'timeout', 'stale', 'rejected', 'error', 'unfinished')
_ARBITER_STATES = ('applied', 'not_applied', 'vetoed', 'not_evaluated')
_COMMAND_KINDS = ('new_plan', 'held', 'protective', 'none')


def timing_comparison(fast, hybrid):
    arms = [summarize_timing(*fast), summarize_timing(*hybrid)]
    if [arm['profile']['mode'] for arm in arms] != ['A', 'D']:
        raise ValueError('timing expects the fast arm A and hybrid arm D in that order')
    a, d = (arm['profile'] for arm in arms)
    match_keys = ('profile_id', 'workload_sha256', 'evidence', 'equipment', 'input_frames', 'warmup_frames',
                  'input_hz', 'max_capture_jitter_ms', 'fast_model_sha256', 'controller_sha256')
    matched = all(a.get(key) == d.get(key) for key in match_keys)
    eligible = matched and all(not arm['qualification_blockers'] for arm in arms)
    report = {'schema_version': 1, 'matched_workload_and_equipment': matched,
              'qualifying_comparison': eligible, 'arms': arms, 'criteria': {}}
    fast_stats, hybrid_stats = (arm['metrics'] for arm in arms)
    report['criteria'] = {
        'slow_latency_p95': _criterion(hybrid_stats['slow_response_ms']['p95'], 300., 'ms', eligible,
                                       hybrid_stats['slow_response_ms']['samples'],
                                       sample_unit='received_responses'),
        'slow_launch_fraction': _criterion(hybrid_stats['slow_launched_per_input']['fraction'], .15, 'fraction',
                                            eligible, hybrid_stats['slow_launched_per_input']['denominator'],
                                            sample_unit='main_input_frames'),
        'new_fast_command_interval_p95': _criterion(hybrid_stats['new_fast_interval_ms']['p95'], 100., 'ms', eligible,
                                                    hybrid_stats['new_fast_interval_ms']['samples'],
                                                    sample_unit='intervals_between_new_commands',
                                                    fast_reference=fast_stats['new_fast_interval_ms']['p95']),
    }
    return report


def summarize_timing(meta, rows):
    meta = versioned(meta)
    mode = enum(meta.get('mode'), ('A', 'D'), 'mode')
    evidence = enum(meta.get('evidence'), ('carla_realtime', 'carla_sensor_replay', 'diagnostic'), 'evidence')
    enum(meta.get('clock'), ('monotonic_ns',), 'clock')
    label(meta.get('profile_id'), 'profile_id')
    sha256(meta.get('workload_sha256'), 'workload_sha256')
    first = integer(meta.get('first_frame_id'), 'first_frame_id')
    count = integer(meta.get('input_frames'), 'input_frames', 1)
    warmup = integer(meta.get('warmup_frames'), 'warmup_frames')
    if warmup >= count:
        raise ValueError('warmup_frames must be smaller than input_frames')
    main_first = first + warmup
    main_count = count - warmup
    hz = number(meta.get('input_hz'), 'input_hz', 1, 200)
    max_jitter_ms = number(meta.get('max_capture_jitter_ms'), 'max_capture_jitter_ms', 0)
    main_start = integer(meta.get('main_start_ns'), 'main_start_ns')
    main_end = integer(meta.get('main_end_ns'), 'main_end_ns', main_start + 1)
    nominal_period_ns = _NS_PER_S / hz
    if not isclose(main_end - main_start, main_count * nominal_period_ns, abs_tol=1, rel_tol=0.):
        raise ValueError('main interval must span exactly the declared number of independent ticks')
    blocked = _profile_blockers(meta, nominal_period_ns)

    table = {}
    trigger = Counter({k: 0 for k in _TRIGGERS})
    slow_states = Counter({k: 0 for k in _SLOW_STATES})
    arbiter_states = Counter({k: 0 for k in _ARBITER_STATES})
    commands = Counter({k: 0 for k in _COMMAND_KINDS})
    completed, capture_reply, capture_command, delivery_latency, fast_latency, new_plans = [], [], [], [], [], []
    usable_within_budget = 0
    max_jitter_ns = 0
    previous_frame = first - 1
    previous_capture = -1
    previous_sim_s = 0.
    previous_command_ns = -1
    previous_applied_capture = None
    active_command = None
    hold_history_known = True
    last_new_source = -1
    last_slow_busy_until = -1
    delivered_frames = 0

    for row in rows:
        frame = integer(row.get('frame_id'), 'frame_id', first)
        if not previous_frame < frame < first + count:
            raise ValueError(f'frame {frame}: reordered, duplicate or outside expected capture interval')
        if frame != previous_frame + 1:
            active_command = None  # absent tick may have changed the active command
            hold_history_known = False
        capture = integer(row.get('capture_ns'), 'capture_ns', previous_capture + 1)
        if previous_applied_capture == frame - 1 and previous_command_ns > capture:
            raise ValueError(f'frame {frame}: the previous applied command missed its actuation tick')
        sim_s = number(row.get('sim_time_s'), 'sim_time_s', 0.)
        if table and not isclose(sim_s - previous_sim_s, (frame - previous_frame) / hz,
                                 abs_tol=.0005, rel_tol=0.):
            raise ValueError(f'frame {frame}: CARLA seconds inconsistent with frame cadence')
        max_jitter_ns = max(max_jitter_ns, abs(capture - (main_start + (frame - main_first) * nominal_period_ns)))
        delivery = optional(integer, row.get('delivery_ns'), 'delivery_ns')
        ready = optional(integer, row.get('fast_ready_ns'), 'fast_ready_ns')
        if (delivery is not None and delivery < capture) or (ready is not None and (delivery is None or ready < delivery)):
            raise ValueError(f'frame {frame}: expected capture <= delivery <= Fast ready when present')
        table[frame] = (capture, ready)
        previous_frame, previous_capture, previous_sim_s = frame, capture, sim_s

        decision = enum(row.get('trigger'), _TRIGGERS, 'trigger')
        if (mode == 'A') != (decision == 'disabled'):
            raise ValueError(f'frame {frame}: only A can disable Slow in the timing comparison')
        if mode == 'D' and (ready is None) != (decision == 'unavailable'):
            raise ValueError(f'frame {frame}: unavailable means no Fast plan to evaluate at this capture')
        slow = _slow(row.get('slow'), ready, frame)
        if (decision == 'launched') != (slow is not None):
            raise ValueError(f'frame {frame}: Slow timestamps required exactly when launched')
        if slow is not None:
            start, end, status, _, deadline = slow
            if start < last_slow_busy_until:
                raise ValueError(f'frame {frame}: overlapping Slow calls on a single-flight profile')
            last_slow_busy_until = end if end is not None else deadline
            if status == 'unfinished':
                blocked.append('unfinished_slow_requests')

        kind, command_id, applied_ns, source = _command(row.get('command'), capture, frame, table)
        if kind == 'new_plan':
            if source <= last_new_source:
                raise ValueError(f'frame {frame}: reapplied an earlier Fast plan as new')
            last_new_source = source
            active_command = (command_id, source)
            hold_history_known = True
        elif kind == 'held':
            if hold_history_known and active_command != (command_id, source):
                raise ValueError(f'frame {frame}: held command does not match the previous command')
            active_command = (command_id, source)
            hold_history_known = True
        else:
            active_command = None
            hold_history_known = True
        if applied_ns is not None:
            if applied_ns <= previous_command_ns:
                raise ValueError(f'frame {frame}: application timestamps must increase monotonically')
            previous_command_ns = applied_ns
            previous_applied_capture = frame

        if frame < main_first:
            continue
        trigger[decision] += 1
        commands[kind] += 1
        if delivery is not None:
            delivered_frames += 1
            delivery_latency.append((delivery - capture) / _NS_PER_MS)
        if ready is not None:
            fast_latency.append((ready - capture) / _NS_PER_MS)
        if kind == 'new_plan' and main_start <= applied_ns < main_end:
            new_plans.append(applied_ns)
            capture_command.append((applied_ns - table[source][0]) / _NS_PER_MS)
        if slow is not None:
            start, end, status, verdict, _ = slow
            slow_states[status] += 1
            arbiter_states[verdict] += 1
            if end is not None:
                elapsed = (end - start) / _NS_PER_MS
                completed.append(elapsed)
                capture_reply.append((end - capture) / _NS_PER_MS)
                usable_within_budget += status == 'usable' and elapsed <= 300.

    observed_main = sum(trigger.values())
    if len(table) != count:
        blocked.append('incomplete_frame_log')
    if not delivered_frames:
        blocked.append('no_sensor_delivery_evidence')
    if commands['new_plan'] != len(new_plans):
        blocked.append('new_fast_command_outside_main_wall_interval')
    if max_jitter_ns / _NS_PER_MS > max_jitter_ms:
        blocked.append('capture_schedule_outside_prespecified_jitter')
    blocked = sorted(set(blocked))

    def to_input(n):
        return _ratio_with_missing(n, main_count, observed_main)

    intervals = [(b - a) / _NS_PER_MS for a, b in zip(new_plans, new_plans[1:])]
    return {
        'profile': meta, 'qualification_blockers': blocked,
        'coverage': {'expected_input_frames': count, 'observed_frame_rows': len(table),
                     'missing_main_rows': main_count - observed_main, 'warmup_frames': warmup,
                     'expected_main_input_frames': main_count, 'observed_main_frame_rows': observed_main,
                     'delivered_frames': delivered_frames, 'duration_wall_s': (main_end - main_start) / _NS_PER_S,
                     'max_abs_capture_jitter_ms': max_jitter_ns / _NS_PER_MS,
                     'nominal_duration_sim_s': main_count / hz},
        'counts': {'trigger': dict(trigger), 'slow_status': dict(slow_states), 'arbiter': dict(arbiter_states),
                   'commands': dict(commands)},
        'metrics': {'new_fast_interval_ms': _quantiles(intervals), 'slow_response_ms': _quantiles(completed),
                    'slow_capture_to_response_ms': _quantiles(capture_reply),
                    'fast_capture_to_ready_ms': _quantiles(fast_latency),
                    'fast_capture_to_actuation_ms': _quantiles(capture_command),
                    'sensor_capture_to_delivery_ms': _quantiles(delivery_latency),
                    'first_new_fast_wait_ms': (new_plans[0] - main_start) / _NS_PER_MS if new_plans else None,
                    'end_after_last_new_fast_ms': (main_end - new_plans[-1]) / _NS_PER_MS if new_plans else None,
                    'new_fast_commands_in_wall_main': len(new_plans),
                    'slow_launched_per_input': to_input(trigger['launched']),
                    'slow_busy_per_input': to_input(trigger['busy']),
                    'slow_overlap_cooldown_per_input': to_input(trigger['overlap_cooldown']),
                    'slow_visibility_cooldown_per_input': to_input(trigger['visibility_cooldown']),
                    'slow_stale_per_input': to_input(slow_states['stale']),
                    'slow_timeout_per_input': to_input(slow_states['timeout']),
                    'slow_applied_per_input': to_input(arbiter_states['applied']),
                    'slow_usable_within_300ms_per_launch': _ratio_with_missing(
                        usable_within_budget, trigger['launched'], trigger['launched'] - slow_states['unfinished']),
                    'slow_timeout_per_launch': fraction(slow_states['timeout'], trigger['launched']),
                    'slow_stale_per_launch': fraction(slow_states['stale'], trigger['launched']),
                    'slow_applied_per_launch': fraction(arbiter_states['applied'], trigger['launched'])},
    }


def _profile_blockers(meta, period_ns):
    blocked = []
    if meta['evidence'] not in ('carla_realtime', 'carla_sensor_replay'):
        blocked.append('not_target_carla_sensor_load')
    independent = flag(meta.get('independent_tick'), 'independent_tick')
    waits = flag(meta.get('wait_for_slow'), 'wait_for_slow')
    if not independent or waits:
        blocked.append('requires_independent_tick_without_waiting_for_slow')
    if not flag(meta.get('real_models_verified'), 'real_models_verified'):
        blocked.append('real_models_not_verified')
    if meta['max_capture_jitter_ms'] >= period_ns / _NS_PER_MS / 2:
        blocked.append('declared_jitter_can_mask_a_missed_tick')
    required_pins = ('fast_model_sha256', 'controller_sha256', 'trace_sha256', 'run_configuration_sha256')
    if meta['mode'] == 'D':
        required_pins += ('slow_model_sha256',)
    for key in required_pins:
        if optional(sha256, meta.get(key), key) is None:
            blocked.append(f'missing_{key}')
    equipment, resources = meta.get('equipment'), meta.get('resources')
    if equipment is None:
        blocked.append('missing_equipment_inventory')
    else:
        obj(equipment, 'equipment')
        os_name = label(equipment.get('os'), 'equipment.os')
        arch = label(equipment.get('arch'), 'equipment.arch')
        label(equipment.get('cpu'), 'equipment.cpu')
        gpu = optional(label, equipment.get('gpu'), 'equipment.gpu')
        integer(equipment.get('ram_bytes'), 'equipment.ram_bytes', 1)
        render = flag(equipment.get('render'), 'equipment.render')
        if os_name.lower() != 'linux' or arch not in ('amd64', 'x86_64') or not gpu or not render:
            blocked.append('requires_linux_amd64_gpu_and_verified_render')
    if resources is None:
        blocked.append('missing_process_resource_measurements')
    else:
        obj(resources, 'resources')
        number(resources.get('sampling_interval_s'), 'resources.sampling_interval_s', .001)
        number(resources.get('cpu_mean_pct'), 'resources.cpu_mean_pct', 0.)
        number(resources.get('gpu_mean_pct'), 'resources.gpu_mean_pct', 0., 100.)
        integer(resources.get('ram_peak_bytes'), 'resources.ram_peak_bytes', 1)
        integer(resources.get('vram_peak_bytes'), 'resources.vram_peak_bytes')
    return blocked


def _slow(value, ready, frame):
    if value is None:
        return None
    obj(value, 'slow')
    if ready is None:
        raise ValueError(f'frame {frame}: no Slow request without a Fast plan')
    start = integer(value.get('start_ns'), 'slow.start_ns', ready)
    deadline = integer(value.get('deadline_ns'), 'slow.deadline_ns', start + 1)
    end = optional(integer, value.get('end_ns'), 'slow.end_ns')
    status = enum(value.get('status'), _SLOW_STATES, 'slow.status')
    verdict = enum(value.get('arbiter'), _ARBITER_STATES, 'slow.arbiter')
    if end is not None and end < start:
        raise ValueError(f'frame {frame}: Slow finishes before it starts')
    if status == 'usable' and (end is None or end > deadline):
        raise ValueError(f'frame {frame}: usable Slow needs a received reply in budget')
    if status == 'timeout' and end is not None and end < deadline:
        raise ValueError(f'frame {frame}: Slow completion precedes the recorded timeout')
    if status in ('stale', 'rejected') and end is None:
        raise ValueError(f'frame {frame}: {status} cannot be known before receiving the reply')
    if status != 'usable' and verdict in ('applied', 'vetoed'):
        raise ValueError(f'frame {frame}: arbiter cannot apply/veto an unusable Slow proposal')
    if status == 'unfinished' and end is not None:
        raise ValueError(f'frame {frame}: unfinished Slow has a completion time')
    return start, end, status, verdict, deadline


def _command(value, capture, frame, table):
    obj(value, 'command')
    kind = enum(value.get('kind'), _COMMAND_KINDS, 'command.kind')
    command_id = optional(label, value.get('id'), 'command.id')
    applied_ns = optional(integer, value.get('applied_ns'), 'command.applied_ns')
    source = optional(integer, value.get('source_frame_id'), 'command.source_frame_id')
    if kind == 'none':
        if any(x is not None for x in (command_id, applied_ns, source)):
            raise ValueError(f'frame {frame}: none command has an application record')
        return kind, command_id, applied_ns, source
    if command_id is None or applied_ns is None or applied_ns < capture:
        raise ValueError(f'frame {frame}: missing or premature applied command')
    if kind in ('new_plan', 'held'):
        if source is None or source > frame or source not in table:
            raise ValueError(f'frame {frame}: command source is not in the causal trace')
        ready = table[source][1]
        if ready is None or ready > applied_ns:
            raise ValueError(f'frame {frame}: source Fast plan not ready at actuation')
    elif source is not None:
        raise ValueError(f'frame {frame}: a protective command is not a new or held plan')
    return kind, command_id, applied_ns, source


def _quantiles(values):
    ordered = sorted(values)
    n = len(ordered)
    return {'samples': n, **{f'p{p}': ordered[ceil(n * p / 100) - 1] if n else None for p in (50, 95, 99)}}


def _ratio_with_missing(numerator, denominator, resolved):
    result = fraction(numerator, denominator)
    if resolved != denominator:
        result['fraction'] = None
        result['unresolved'] = denominator - resolved
    return result


def _criterion(measured, max_allowed, unit, qualification, samples, *, sample_unit, fast_reference=None):
    status = ('not_qualified' if not qualification else 'insufficient_data' if measured is None
              else 'met' if measured <= max_allowed else 'not_met')
    return {'status': status, 'observed': measured, 'upper_threshold': max_allowed, 'units': unit,
            'sample_count': samples, 'sample_unit': sample_unit, 'fast_only_reference': fast_reference}


def summarize_legacy_paced(doc):
    if obj(doc, 'legacy trace').get('schema') != 'mv-paced-handover-v1':
        raise ValueError('expected a legacy mv-paced-handover-v1 trace')
    metrics = obj(doc.get('metrics'), 'metrics')
    ticks, captures = doc.get('ticks'), doc.get('captures')
    if not isinstance(ticks, list) or not isinstance(captures, list):
        raise ValueError('missing legacy capture or tick arrays')
    counts = Counter(row['applied']['source'] for row in ticks)
    dispositions = Counter(row.get('admission', row.get('dispatch')) for row in captures)
    staged = [row['issued_wall_s'] for row in ticks if row['applied']['source'] == 'new_bound_reply']
    new_intervals = [(b - a) * 1000 for a, b in zip(staged, staged[1:])]
    return {'scope': 'Archived wall-paced local plant, not official CARLA or a qualified timing test',
            'qualification_status': 'not_qualified', 'branch': doc.get('branch'), 'mode': doc.get('mode'),
            'wall_duration_s': metrics['wall_elapsed_s'], 'capture_opportunities': len(captures),
            'physics_ticks': len(ticks), 'capture_dispositions': dict(dispositions), 'command_counts': dict(counts),
            'new_bound_reply_interval_ms': _quantiles(new_intervals), 'slow_launch_fraction': None,
            'slow_response_ms': None, 'slow_reason_unavailable': 'missing per-request start/finish/trigger evidence',
            'outcome': {'termination': metrics['termination'], 'any_contact': metrics['first_contact_us'] is not None,
                        'reached_goal': metrics['reached_goal'], 'progress_m': metrics['progress_m']}}
