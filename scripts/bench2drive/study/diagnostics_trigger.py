"""Evaluate three triggers on the same frozen windows and paired decision replays."""

from collections import Counter

from .diagnostics_io import (array, canonical_sha256, enum, flag, fraction, integer, keyed_rows, label, number,
                             obj, sha256, versioned)


HORIZON_S = 2.5
POLICIES = ('contact', 'contact_or_occlusion', 'periodic')
_PREFIX = ('route_id', 'seed', 'frame_id', 'observation_sha256', 'fast_candidates_sha256')


def trigger_report(protocol, rows):
    protocol = versioned(protocol)
    if number(protocol.get('horizon_s'), 'horizon_s') != HORIZON_S:
        raise ValueError('expected a prespecified 2.5 s decision horizon')
    analysis_scope = enum(protocol.get('scope'), ('pilot', 'official', 'diagnostic'), 'scope')
    threshold = number(protocol.get('occluded_ratio_threshold'), 'occluded_ratio_threshold', 0., 1.)
    sha256(protocol.get('corridor_spec_sha256'), 'corridor_spec_sha256')
    label(protocol.get('corridor_rule'), 'corridor_rule')
    stride = integer(protocol.get('periodic_stride_ticks'), 'periodic_stride_ticks', 1)
    phase = integer(protocol.get('periodic_phase_ticks'), 'periodic_phase_ticks')
    if phase >= stride:
        raise ValueError('periodic phase must be less than the stride')
    max_gap = number(protocol.get('max_periodic_rate_gap'), 'max_periodic_rate_gap', 0., 1.)
    planned = keyed_rows(array(protocol.get('windows'), 'windows'), 'window_id')
    supplied = keyed_rows(rows, 'window_id')
    if not supplied.keys() <= planned.keys():
        raise ValueError('trigger observations must belong to prespecified windows')
    if len({_prefix(win)[:3] for win in planned.values()}) != len(planned):
        raise ValueError('trigger sample repeats a route, seed, frame')

    outcomes = [_window(window, supplied.get(key), threshold, stride, phase) for key, window in planned.items()]
    comparable_rate_rows = [v for v in outcomes if all(x is not None for x in v['triggered'].values())]
    methods = {policy: {**_method(comparable_rate_rows, policy),
                        'with_available_decisions': _method(outcomes, policy)} for policy in POLICIES}
    clock_rate = len(comparable_rate_rows)
    rate_gap = abs(sum(int(r['triggered']['periodic']) - int(r['triggered']['contact_or_occlusion'])
                       for r in comparable_rate_rows)) / clock_rate if clock_rate else None
    control_coverage = Counter(w['control_coverage'] for w in outcomes)
    pair_coverage = Counter(w['pair_coverage'] for w in outcomes)
    pairs = [w for w in outcomes if w['pair_coverage'] == 'matched']
    pair_effect = Counter(w['outcome_change'] for w in pairs)
    return {'schema_version': 1, 'scope': analysis_scope, 'protocol_sha256': canonical_sha256(protocol),
            'planned_windows': len(planned), 'supplied_windows': len(supplied), 'horizon_s': HORIZON_S,
            'matched_decision_windows': len(comparable_rate_rows),
            'control_coverage': dict(control_coverage), 'pair_coverage': dict(pair_coverage),
            'counterfactual_effect': dict(pair_effect), 'methods': methods,
            'comparable_periodic_rate': {'abs_fraction_gap': rate_gap, 'max_allowed': max_gap,
                                         'matched_decision_windows': clock_rate,
                                         'within_tolerance': None if rate_gap is None else rate_gap <= max_gap},
            'windows': outcomes}


def _window(window, row, threshold, stride, phase):
    context = _prefix(window)
    relative_frame = integer(window.get('episode_tick'), 'episode_tick')
    baseline = label(window.get('fast_choice_id'), 'fast_choice_id')
    periodic = relative_frame % stride == phase
    result = {'window_id': window['window_id'], **{name: value for name, value in zip(_PREFIX[:3], context[:3])},
              'triggered': {'contact': None, 'contact_or_occlusion': None, 'periodic': periodic},
              'runtime': {}, 'control_contact': None, 'alternative_contact': None, 'control_coverage': 'missing_window',
              'pair_coverage': 'missing_window', 'outcome_change': None, 'control_min_clearance_m': None,
              'alternative_min_clearance_m': None, 'clearance_change_m': None, 'unobserved_corridor_fraction': None}
    if row is None:
        return result
    if _prefix(row) != context:
        raise ValueError(f'{window["window_id"]}: observation, candidate bank or prefix changed')

    ratio = _occlusion_ratio(row)
    contact = _contact_forecast(row)
    with_occlusion = _logical_or(contact, None if ratio is None else ratio > threshold)
    result['unobserved_corridor_fraction'] = ratio
    result['triggered'].update(contact=contact, contact_or_occlusion=with_occlusion)
    start_state = sha256(row.get('decision_state_sha256'), 'decision_state_sha256')
    runtime = obj(row.get('runtime', {}), 'runtime')
    if not runtime.keys() <= set(POLICIES):
        raise ValueError('unknown runtime policy')
    for policy, value in runtime.items():
        info = obj(value, f'runtime.{policy}')
        if _prefix(info) != context:
            raise ValueError(f'{policy}: runtime evidence is not from the same observation and Fast bank')
        launched = flag(info.get('launched'), 'launched')
        on_time = flag(info.get('on_time_usable'), 'on_time_usable')
        selected = info.get('selected_id')
        if selected is not None:
            label(selected, 'runtime.selected_id')
        changed = None if selected is None else selected != baseline
        if (launched and result['triggered'][policy] is not True) or (on_time and not launched) or (changed and not on_time):
            raise ValueError(f'{policy}: launch, bounded response and command states are inconsistent')
        result['runtime'][policy] = {'launched': launched, 'on_time_usable': on_time, 'changed_action': changed}

    control, reason = _arm(row.get('fast_replay'), context, start_state, baseline)
    result['control_coverage'] = reason
    if reason != 'matched':
        result['pair_coverage'] = f'control_{reason}'
        return result
    result['control_contact'], result['control_min_clearance_m'] = control
    result['control_trajectory_id'] = baseline
    alt = row.get('alternative_id')
    if alt is None:
        if row.get('alternative_replay') is not None:
            raise ValueError('alternative replay without a declared alternative candidate')
        result['pair_coverage'] = 'no_alternative_selected'
        return result
    label(alt, 'alternative_id')
    result['alternative_trajectory_id'] = alt
    if alt == baseline:
        raise ValueError('counterfactual alternative equals the original Fast trajectory')
    alternative, reason = _arm(row.get('alternative_replay'), context, start_state, alt)
    if reason != 'matched':
        result['pair_coverage'] = f'alternative_{reason}'
        return result
    result['alternative_contact'], result['alternative_min_clearance_m'] = alternative
    result['clearance_change_m'] = alternative[1] - control[1]
    result['pair_coverage'] = 'matched'
    result['outcome_change'] = ('prevented' if control[0] and not alternative[0]
                                else 'introduced' if alternative[0] and not control[0]
                                else 'both_contact' if control[0] else 'both_clear')
    return result


def _prefix(value):
    return (label(value.get('route_id'), 'route_id'), integer(value.get('seed'), 'seed'),
            integer(value.get('frame_id'), 'frame_id'), sha256(value.get('observation_sha256'), 'observation_sha256'),
            sha256(value.get('fast_candidates_sha256'), 'fast_candidates_sha256'))


def _contact_forecast(value):
    if 'fast_contact_time_s' not in value:
        return None
    contact_at = value['fast_contact_time_s']
    if contact_at is None:
        return False
    number(contact_at, 'fast_contact_time_s', 0., HORIZON_S)
    return True


def _occlusion_ratio(value):
    n, total = value.get('occluded_cells'), value.get('corridor_cells')
    if n is None and total is None:
        return None
    n, total = integer(n, 'occluded_cells'), integer(total, 'corridor_cells')
    if n > total:
        raise ValueError('occluded_cells exceeds corridor_cells')
    return n / total if total else None


def _logical_or(a, b):
    return True if a is True or b is True else False if a is False and b is False else None


def _arm(value, context, state, candidate):
    if value is None:
        return None, 'missing'
    obj(value, 'replay')
    if _prefix(value) != context:
        return None, 'prefix_mismatch'
    if sha256(value.get('initial_state_sha256'), 'initial_state_sha256') != state:
        return None, 'state_mismatch'
    if (label(value.get('applied_trajectory_id'), 'applied_trajectory_id') != candidate
            or not flag(value.get('requested_control_followed'), 'requested_control_followed')):
        return None, 'control_mismatch'
    duration = number(value.get('covered_s'), 'covered_s', 0., HORIZON_S)
    if not flag(value.get('complete'), 'complete') or duration != HORIZON_S:
        return None, 'incomplete_horizon'
    return (flag(value.get('contact'), 'contact'), number(value.get('min_clearance_m'), 'min_clearance_m')), 'matched'


def _method(windows, policy):
    known_decisions = [r for r in windows if r['triggered'][policy] is not None]
    valid = [r for r in known_decisions if r['control_contact'] is not None]
    counts = Counter({k: 0 for k in ('TP', 'FP', 'TN', 'FN')})
    for row in valid:
        positive = row['triggered'][policy]
        truth = row['control_contact']
        key = 'TP' if positive and truth else 'FP' if positive else 'FN' if truth else 'TN'
        counts[key] += 1
    tp, fp, tn, fn = (counts[k] for k in ('TP', 'FP', 'TN', 'FN'))
    tp_evidence = [row['runtime'][policy] for row in valid
                   if row['triggered'][policy] and row['control_contact'] and policy in row['runtime']]
    return {'confusion': dict(counts), 'planned_windows': len(windows), 'label_and_decision_pairs': len(valid),
            'decisions_present': len(known_decisions),
            'trigger_fraction_on_known_inputs': fraction(sum(r['triggered'][policy] for r in known_decisions),
                                                         len(known_decisions)),
            'precision': fraction(tp, tp + fp), 'recall': fraction(tp, tp + fn),
            'false_positive_rate': fraction(fp, fp + tn), 'missed_dangerous_window_fraction': fraction(fn, fn + tp),
            'true_positive_runtime_coverage': fraction(len(tp_evidence), tp),
            'true_positive_with_on_time_reply': _on_tp([r['on_time_usable'] for r in tp_evidence], tp),
            'true_positive_with_changed_action': _on_tp([r['changed_action'] for r in tp_evidence], tp)}


def _on_tp(states, tp):
    result = fraction(sum(v is True for v in states), tp)
    missing = tp - sum(v is not None for v in states)
    if missing:
        result['fraction'] = None
        result['unresolved'] = missing
    return result
