"""Replay paired 2.5 s trajectories in the deterministic rendered local plant.

No CARLA or extra model inference. The evaluator reconstructs Fast's causal
control prefix, re-renders the decision capture, then executes a bound candidate
without further replanning. This is not an official route or a measurement of
Slow's asynchronous influence. The 20 Hz discrete evaluator may miss contact
between ticks. Overlapping actors remain scripted after measured contact so the
horizon is fully observed, not a post-impact dynamics model.
"""

import argparse
from collections import Counter
import csv
from dataclasses import replace
from hashlib import sha256 as sha256_bytes
import json
from math import cos, hypot, isclose, pi, radians, remainder, sin
from pathlib import Path

from carla_wire import CAMERA_NAMES, CAMERA_SHAPE, ControlReply, FRAME_PERIOD_US, FrameStamp
from reactive_occlusion_world import (
    OCCLUSION_BRANCHES, OcclusionWireWorld, PEDESTRIAN_END_Y_M, PEDESTRIAN_HALF_LENGTH_M,
    PEDESTRIAN_HALF_WIDTH_M, PEDESTRIAN_SPEED_MPS, PEDESTRIAN_START_Y_M,
)
from reactive_wire_world import (
    EGO_CENTER_FROM_REAR_M, EGO_HALF_LENGTH_M, EGO_HALF_WIDTH_M, MAX_BRAKE_MPS2, MAX_THROTTLE_MPS2,
    OBSERVATION_STRIDE_TICKS, ROAD_HALF_WIDTH_M, _Vehicle, _describe,
)

from .diagnostics_io import array, canonical_sha256, file_sha256, integer, label, number, obj, read_json, sha256, write_json
from .diagnostics_trigger import HORIZON_S, trigger_report


DT_S = FRAME_PERIOD_US / 1e6
HORIZON_TICKS = round(HORIZON_S / DT_S)
INTERVAL_S = .5
TRACKING_TOLERANCE_M = .025
GEOMETRY_TOLERANCE_M = 1e-5
ACTUATOR_TOLERANCE = 1e-7
ALTERNATIVE_PRIORITY = ('brake', 'ease_off', 'ease_brake_75', 'ease_brake_50', 'ease_brake_25',
                        'maintain', 'ease_forward', 'accelerate')
DEFAULT_FRAMES = (20, 30, 50, 80, 100, 120, 130, 140)
DEFAULT_SHIFT = {'clear-exit': 0, 'occluded-hold': 0, 'occluded-exit': 10}
CORRIDOR_RULE = ('Pilot Fast forecast: predict contact within 2.5 s OR greater than 35% of the braking '
                 'corridor is not observed. Road support from the current frame; t-step 0.05 s; travel '
                 'distance = v*0.30 + v^2/(2*4.0), clipped to the candidate support; excludes initial '
                 'footprint. Empty corridor counts as unknown for the occlusion comparison.')


def frozen_state(world):
    return {'frame_id': world.ticks, 'pose_xyz_rpy_ue': list(world._ego.pose), 'motion_ue': list(world._ego.motion),
            'pedestrian_x_m': world._person_x, 'pedestrian_y_m': world._person_y, 'pedestrian_exits': world._is_exit,
            'exit_tick': world._approach.exit_tick, 'van_lo': list(world._van.lo), 'van_hi': list(world._van.hi),
            'contact_before': world._contact_us is not None}


def recorded_protocol(sources, frames, phase, stride, max_rate_gap):
    planned, records = [], {}
    for (scene, shift, seed), (path, run) in sources.items():
        route, by_frame = f'{scene}@{shift:+d}', {} if run is None else _rows_by_frame(run)
        for frame in frames:
            window_id = f'{route}/seed{seed}/f{frame}'
            row = by_frame.get(frame)
            worker = {} if row is None else row.get('worker') or {}
            observation = None if row is None else row['observation'].get('source_sha256')
            sentinel = canonical_sha256({'missing_receipt': window_id})
            if window_id in records:
                raise ValueError(f'duplicate local source window: {window_id}')
            planned.append({'window_id': window_id, 'route_id': route, 'seed': seed, 'frame_id': frame,
                            'episode_tick': frame, 'observation_sha256': observation or sentinel,
                            'fast_candidates_sha256': worker.get('fast_candidates_sha256') or sentinel,
                            'fast_choice_id': worker.get('fast_choice_id') or 'unrecorded'})
            records[window_id] = (path, run, row)
    protocol = _protocol(planned, phase, stride, max_rate_gap, evidence='rendered_local_recorded_fast')
    protocol['capture_files'] = {path.name: file_sha256(path) for path, run in sources.values() if run is not None}
    protocol['pinned_frame_selection'] = list(frames)
    return protocol, records


def replay_recorded(protocol, records):
    rows, branches, receipts = [], {}, {}
    source_windows = {}
    for window in protocol['windows']:
        source_windows.setdefault(records[window['window_id']][0], []).append(window)
    for path, windows in source_windows.items():
        _, run, _ = records[windows[0]['window_id']]
        if run is None:
            receipts.update({w['window_id']: f'missing_planned_source: {path.name}' for w in windows})
            continue
        try:
            states = replay_prefix(run, [w['frame_id'] for w in windows])
        except ValueError as exc:
            receipts.update({w['window_id']: f'prefix_verification_error: {exc}' for w in windows})
            continue
        for window in windows:
            name, frame = window['window_id'], window['frame_id']
            _, _, receipt = records[name]
            worker = None if receipt is None else receipt.get('worker')
            if worker is None or 'candidate_poses' not in worker:
                receipts[name] = 'missing_frozen_candidate_receipt'
                continue
            initial = states.get(frame)
            if initial is None:
                receipts[name] = 'unreproduced_prefix'
                continue
            try:
                row, traces, qualification = _recorded_window(window, receipt, worker, initial)
            except ValueError as exc:
                receipts[name] = f'invalid_frozen_receipt: {exc}'
                continue
            rows.append(row)
            branches[name] = traces
            receipts[name] = qualification
    return rows, branches, receipts


def replay_prefix(run, target_frames):
    """Use recorded, source-bound A commands; re-render requested checkpoints."""
    scene, shift, _seed = _identity(run)
    rows = _rows_by_frame(run)
    targets = set(target_frames)
    if not targets or not rows:
        return {}
    first = next(iter(rows.values()))
    session = label(first['observation'].get('session'), 'session')
    world = OcclusionWireWorld(scene, session=session, approach='long')
    world._ego.x_m, world._ego.speed_mps = -2.5, 5.
    world._approach = replace(world._approach, exit_tick=world._approach.exit_tick + OBSERVATION_STRIDE_TICKS + shift,
                              deadline_ticks=world._approach.deadline_ticks + OBSERVATION_STRIDE_TICKS)
    _advance_prefix(world, (0., 0., 0.), OBSERVATION_STRIDE_TICKS)
    results = {}
    last_target = max(targets)
    for frame, row in rows.items():
        if frame > last_target or world.termination is not None or frame != world.ticks:
            break
        obs = row['observation']
        stamp = world._ego.pose, world._ego.motion, frame * FRAME_PERIOD_US
        expected = tuple(obs['pose_xyz_rpy_ue']), tuple(obs['motion_ue']), obs['sim_us']
        if stamp != expected or obs['session'] != session:
            break
        if frame in targets:
            packet = world.observe()
            if packet.sha256 != obs['source_sha256'] or _describe(packet)['pixel_sha256'] != obs['pixel_sha256']:
                break
            results[frame] = frozen_state(world)
        reply = row['reply']
        if row.get('retired_reason') is not None or row.get('applied_ticks', 0) <= 0:
            break
        if any(reply[key] != obs[key] for key in ('session', 'frame', 'sim_us', 'source_sha256')):
            break
        control = ControlReply(FrameStamp(session, frame, frame * FRAME_PERIOD_US),
                               obs['source_sha256'], reply['status'], tuple(reply['control'])).control
        done = _advance_prefix(world, control, row['applied_ticks'])
        if done != row['applied_ticks']:
            break
    return results


def _advance_prefix(world, control, ticks):
    if control[0] != 0. or not 1 <= ticks <= OBSERVATION_STRIDE_TICKS:
        raise ValueError('recorded prefix is not a straight calibrated local control segment')
    ax = MAX_THROTTLE_MPS2 * control[1] - MAX_BRAKE_MPS2 * control[2]
    advanced = 0
    while advanced < ticks and world.termination is None:
        world._integrate(ax, 0.)
        world._ticks += 1
        advanced += 1
        world._current = None
        world._sample_scene()
    return advanced


def _identity(run):
    scene = run.get('scene')
    if scene not in OCCLUSION_BRANCHES:
        raise ValueError('unrecognized rendered local scene')
    shift = run.get('exit_shift_ticks', DEFAULT_SHIFT[scene])
    if type(shift) is not int or not -10 <= shift <= 10 or (scene == 'occluded-hold' and shift):
        raise ValueError('unknown rendered local exit shift')
    return scene, shift, integer(run.get('seed', 0), 'seed')


def pilot_sources(directory):
    inventory = directory / 'protocol.json'
    result = {}
    for path in sorted(directory.glob('*-A-trace.json')):
        run = read_json(path)
        if run.get('mode') != 'A' or run.get('input_audit_only'):
            raise ValueError(f'{path.name}: expected a standard mode-A source')
        identity = _identity(run)
        if identity in result:
            raise ValueError(f'{path.name}: duplicate local source identity')
        result[identity] = (path, run)
    if inventory.is_file():
        manifest = read_json(inventory)
        planned = {}
        for value in array(manifest.get('scenes'), 'scenes'):
            case = {'scene': value} if isinstance(value, str) else obj(value, 'scene')
            scene, shift, seed = identity = _identity(case)
            if identity in planned:
                raise ValueError('duplicate local planned source identity')
            stem = f'{scene}@{shift:+03}' if manifest.get('fast_screen') else scene
            planned[identity] = (directory / f'{stem}-A-trace.json', None)
        if not result.keys() <= planned.keys():
            raise ValueError('mode-A source not declared in the local pilot protocol')
        result = {**planned, **result}
        if not result:
            raise ValueError('no planned A receipts in the pilot directory')
    return result


def _rows_by_frame(run):
    rows = {}
    for row in array(run.get('trace'), 'trace'):
        row = obj(row, 'trace row')
        obs = obj(row.get('observation'), 'observation')
        frame = integer(obs.get('frame'), 'frame')
        if rows and frame <= next(reversed(rows)):
            raise ValueError('local A trace has repeated or unordered frames')
        rows[frame] = row
    return rows


def _recorded_window(window, receipt, worker, initial):
    if (worker.get('source_sha256') != window['observation_sha256'] or worker.get('frame') != window['frame_id']
            or receipt['reply'].get('source_sha256') != window['observation_sha256']):
        raise ValueError('candidate trace not bound to the reconstructed capture')
    logged = receipt.get('fork_initial_state') or receipt.get('fork_state')
    checkpoint = initial if logged is None else {**initial, **obj(logged, 'fork_initial_state')}
    geometry = _verified_bank(worker, window)
    reference = obj(worker.get('plan_reference_pose'), 'plan_reference_pose')
    _check_pose(initial, reference)
    baseline = window['fast_choice_id']
    if baseline not in geometry:
        raise ValueError('selected Fast trajectory absent from its frozen bank')
    eligible = set(array(worker.get('fast_eligible_ids', list(geometry)), 'fast_eligible_ids'))
    alternative = next((name for name in ALTERNATIVE_PRIORITY
                        if name != baseline and name in eligible and name in geometry), None)
    expected_actuation = (receipt['reply']['control'] if receipt['reply']['status'] == 'candidate'
                          and receipt.get('applied_ticks', 0) > 0 else None)
    if expected_actuation is None:
        raise ValueError('Fast choice lacked applied candidate control at the decision')
    row, trace = paired_fork(window, checkpoint, initial, geometry, alternative, expected_actuation)
    row.update({name: worker[name] for name in ('fast_contact_time_s', 'occluded_cells', 'corridor_cells') if name in worker})
    if row.get('corridor_cells') == 0:
        row['corridor_cells'] = row['occluded_cells'] = None
    row['alternative_origin'] = ('fixed_eligible_bank_priority' if 'fast_eligible_ids' in worker else 'fixed_bank_priority')
    state_match = canonical_sha256(checkpoint) == canonical_sha256(initial)
    return row, trace, 'source_state_verified' if state_match else 'source_state_mismatch'


def _verified_bank(worker, window):
    payload, trajectories = [], {}
    for entry in array(worker.get('candidate_poses'), 'candidate_poses'):
        entry = obj(entry, 'candidate')
        name = label(entry.get('candidate_id'), 'candidate_id')
        dt = number(entry.get('interval_s'), 'interval_s')
        poses = array(entry.get('ego_poses'), 'ego_poses')
        if name in trajectories:
            raise ValueError('duplicate trajectory ID')
        payload.append((name, entry['interval_s'], poses))
        trajectories[name] = (dt, poses)
    recomputed = sha256_bytes(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if recomputed != sha256(window['fast_candidates_sha256'], 'fast_candidates_sha256'):
        raise ValueError('frozen candidate geometry does not match the original Fast bank hash')
    return trajectories


def _check_pose(state, source):
    x, y, _z, roll, pitch, yaw = state['pose_xyz_rpy_ue']
    dx, dy, heading = (number(source.get(k), f'plan_reference_pose.{k}') for k in ('x', 'y', 'heading'))
    if (abs(roll) > 1e-8 or abs(pitch) > 1e-8 or abs(dx - x) > 1e-8 or abs(dy + y) > 1e-8
            or abs(remainder(heading + radians(yaw), 2 * pi)) > 1e-8):
        raise ValueError('rear-axle FLU plan reference does not match the independently rendered UE capture')


def _protocol(windows, phase, stride, max_rate_gap, *, evidence):
    return {'schema_version': 1, 'scope': 'diagnostic', 'evidence': evidence, 'horizon_s': HORIZON_S,
            'occluded_ratio_threshold': .35, 'corridor_rule': CORRIDOR_RULE,
            'corridor_spec_sha256': canonical_sha256(CORRIDOR_RULE), 'periodic_phase_ticks': phase,
            'periodic_stride_ticks': stride, 'max_periodic_rate_gap': max_rate_gap, 'windows': windows,
            'allow_replanning_after_fork': False, 'plant_tick_s': DT_S,
            'alternative_priority': ALTERNATIVE_PRIORITY, 'tracking_tolerance_m': TRACKING_TOLERANCE_M}


def paired_fork(window, checkpoint, initial, trajectories, alternative, expected_actuation=None):
    if any(state.get('frame_id') != window['frame_id'] for state in (checkpoint, initial)):
        raise ValueError('checkpoint frame does not match the frozen decision')
    measured = canonical_sha256(initial)
    expected = canonical_sha256(checkpoint)
    row = {**window, 'decision_state_sha256': expected}
    traces = {'reconstructed_initial_state': initial, 'checkpoint_sha256': expected, 'reconstructed_sha256': measured}
    choices = (('fast', window['fast_choice_id'], expected_actuation), ('alternative', alternative, None))
    for name, trajectory_id, original_command in choices:
        if trajectory_id is None:
            continue
        if trajectory_id not in trajectories:
            raise ValueError('fork trajectory absent from the source bank')
        if measured != expected:
            summary, samples = _untracked('state_mismatch')
        else:
            summary, samples = execute(initial, trajectories[trajectory_id], original_command)
        row[f'{name}_replay'] = {**window, 'applied_trajectory_id': trajectory_id,
                                'initial_state_sha256': measured, **summary}
        traces[name] = {'trajectory_id': trajectory_id, **summary, 'samples': samples}
    if alternative is not None:
        row['alternative_id'] = alternative
    return row, traces


def execute(initial, trajectory, expected_actuation=None):
    dt, poses = trajectory
    if dt != INTERVAL_S or len(poses) < round(HORIZON_S / INTERVAL_S):
        return _untracked('insufficient_exact_horizon')
    sampled = []
    for pose in poses[:round(HORIZON_S / INTERVAL_S)]:
        if len(pose) != 3:
            return _untracked('invalid_candidate_geometry')
        x, y, yaw = (number(pose[i], 'candidate pose') for i in range(3))
        if abs(y) > GEOMETRY_TOLERANCE_M or abs(yaw) > 1e-8 or x < 0.:
            return _untracked('outside_straight_local_controller_scope')
        sampled.append(x)
    x0, y0, _z, _roll, _pitch, yaw = initial['pose_xyz_rpy_ue']
    speed, vy, ax, ay = initial['motion_ue']
    if speed < 0. or abs(vy) > .25:
        return _untracked('outside_straight_local_controller_scope')
    ego = _Vehicle(x0, y0, radians(yaw), speed, ax, ay)
    start_clock = initial['frame_id']
    samples = [_sample(ego, initial, start_clock, None)]
    reached_s = 0.
    for index, target in enumerate(sampled):
        if index and target < sampled[index - 1] - GEOMETRY_TOLERANCE_M:
            return _untracked('reverse_candidate', samples)
        remaining = max(0., target - reached_s)
        if index == 0 and expected_actuation is not None:
            # Match `_longitudinal_effort` on the observed first half-second;
            # its algebra does not assume the zero-speed clamp between ticks.
            acceleration = 2. * (remaining - ego.speed_mps * INTERVAL_S) / INTERVAL_S**2
        else:
            acceleration = _acceleration_to_distance(ego.speed_mps, remaining)
        if acceleration is None:
            return _untracked('invalid_local_actuator_request', samples)
        if index == 0 and expected_actuation is not None:
            steer, throttle, brake = expected_actuation
            measured_ax = MAX_THROTTLE_MPS2 * throttle - MAX_BRAKE_MPS2 * brake
            if steer != 0. or not isclose(acceleration, measured_ax, abs_tol=ACTUATOR_TOLERANCE, rel_tol=0.):
                return _untracked('original_fast_control_mismatch', samples)
            acceleration = measured_ax
        for _ in range(round(INTERVAL_S / DT_S)):
            _integrate_straight(ego, acceleration)
            samples.append(_sample(ego, initial, start_clock + len(samples), acceleration))
        reached_s = (ego.x_m - x0) * cos(ego.yaw_rad) + (ego.y_m - y0) * sin(ego.yaw_rad)
        if abs(reached_s - target) > TRACKING_TOLERANCE_M:
            return _untracked('candidate_tracking_error', samples)
    if len(samples) != HORIZON_TICKS + 1:
        raise ValueError('the local plant did not preserve the complete 20 Hz observation horizon')
    contact = next((sample for sample in samples if sample['contacts']), None)
    return {'covered_s': HORIZON_S, 'complete': True, 'requested_control_followed': True,
            'contact': contact is not None, 'first_contact_s': None if contact is None else contact['offset_s'],
            'first_contact_objects': [] if contact is None else contact['contacts'],
            'min_clearance_m': min(s['min_clearance_m'] for s in samples),
            'road_departure': any(s['road_departure'] for s in samples),
            'reason': 'completed_nominal_local_tracking'}, samples


def _acceleration_to_distance(speed, distance):
    # A previous exact braking segment may leave sub-nanometre floating drift.
    if distance <= 1e-8 and speed <= 1e-6:
        return 0.
    if distance <= 0.:
        return None
    a = (-speed**2 / (2 * distance) if distance < .5 * speed * INTERVAL_S
         else 2 * (distance - speed * INTERVAL_S) / INTERVAL_S**2)
    if not -MAX_BRAKE_MPS2 - ACTUATOR_TOLERANCE <= a <= MAX_THROTTLE_MPS2 + ACTUATOR_TOLERANCE:
        return None
    return min(MAX_THROTTLE_MPS2, max(-MAX_BRAKE_MPS2, a))


def _integrate_straight(ego, ax):
    active = min(DT_S, ego.speed_mps / -ax) if ax < 0. else DT_S
    d = ego.speed_mps * active + .5 * ax * active**2
    ego.x_m += d * cos(ego.yaw_rad)
    ego.y_m += d * sin(ego.yaw_rad)
    ego.speed_mps = max(0., ego.speed_mps + ax * DT_S)
    ego.ax_mps2 = ax if ego.speed_mps > 0 else max(ax, 0.)


def _untracked(reason, samples=()):
    return {'covered_s': 0. if not samples else samples[-1]['offset_s'], 'complete': False,
            'requested_control_followed': False, 'reason': reason}, list(samples)


def _sample(ego, state, tick, ax):
    person_y = state['pedestrian_y_m']
    if state['pedestrian_exits'] and tick >= state['exit_tick']:
        person_y = min(PEDESTRIAN_END_Y_M, PEDESTRIAN_START_Y_M + PEDESTRIAN_SPEED_MPS * (tick - state['exit_tick']) * DT_S)
    lo, hi = state['van_lo'], state['van_hi']
    bodies = {'pedestrian': (state['pedestrian_x_m'], person_y, PEDESTRIAN_HALF_LENGTH_M, PEDESTRIAN_HALF_WIDTH_M),
              'parked_van': ((lo[0] + hi[0]) / 2., (lo[1] + hi[1]) / 2., (hi[0] - lo[0]) / 2., (hi[1] - lo[1]) / 2.)}
    clearances = {name: _signed_clearance(ego, *box) for name, box in bodies.items()}
    center_y = ego.y_m + EGO_CENTER_FROM_REAR_M * sin(ego.yaw_rad)
    width_y = EGO_HALF_LENGTH_M * abs(sin(ego.yaw_rad)) + EGO_HALF_WIDTH_M * abs(cos(ego.yaw_rad))
    return {'frame_id': tick, 'offset_s': (tick - state['frame_id']) * DT_S, 'ego_pose_xyz_rpy_ue': ego.pose,
            'ego_speed_mps': ego.speed_mps, 'applied_ax_mps2': ax, 'pedestrian_xy_ue_m': [bodies['pedestrian'][0], person_y],
            'min_clearance_m': min(clearances.values()), 'clearance_m_by_object': clearances,
            'contacts': [name for name, clearance in clearances.items() if clearance <= 0.],
            'road_departure': abs(center_y) + width_y > ROAD_HALF_WIDTH_M}


def _signed_clearance(ego, x, y, hw, hl):
    # Separating-axis penetration is signed; for disjoint footprints the
    # vertex-to-oriented-box distances give actual Euclidean clearance.
    c, s = cos(ego.yaw_rad), sin(ego.yaw_rad)
    u, v = abs(c), abs(s)
    center_x = ego.x_m + EGO_CENTER_FROM_REAR_M * c
    center_y = ego.y_m + EGO_CENTER_FROM_REAR_M * s
    dx, dy = x - center_x, y - center_y
    ew, eh = EGO_HALF_LENGTH_M, EGO_HALF_WIDTH_M
    gaps = (abs(dx) - hw - ew * u - eh * v, abs(dy) - hl - ew * v - eh * u,
            abs(dx*c + dy*s) - ew - hw*u - hl*v, abs(-dx*s + dy*c) - eh - hw*v - hl*u)
    if max(gaps) <= 0.:
        return max(gaps)
    distances = []
    for a in (-1, 1):
        for b in (-1, 1):
            mx, my = a*ew*c - b*eh*s - dx, a*ew*s + b*eh*c - dy
            distances.append(hypot(max(0., abs(mx) - hw), max(0., abs(my) - hl)))
            nx, ny = dx + a*hw, dy + b*hl
            distances.append(hypot(max(0., abs(nx*c + ny*s) - ew), max(0., abs(-nx*s + ny*c) - eh)))
    return min(distances)


def calibration():
    # This bank/evidence exercises the evaluator; it is not Fast/Slow output.
    cases = (
        ('prevent-animated-crossing', 'maintain', 'brake', 0.9, .8, True, False),
        ('introduce-animated-crossing', 'brake', 'maintain', None, .1, True, False),
        ('unchanged-safe-screen', 'maintain', 'brake', 1.2, .2, False, False),
        ('mismatched-checkpoint', 'maintain', 'brake', .4, .45, True, True),
    )
    bank = {'maintain': (INTERVAL_S, _straight_poses(5., 0.)), 'brake': (INTERVAL_S, _straight_poses(5., -2.4))}
    windows, rows, branches, receipts = [], [], {}, {}
    for index, (case, fast, alternative, forecast_contact, obscured, crosses, mismatch) in enumerate(cases):
        frame = 100 + 10 * index
        initial = {'frame_id': frame, 'pose_xyz_rpy_ue': [0., 0., 0., 0., 0., 0.], 'motion_ue': [5., 0., 0., 0.],
                   'pedestrian_x_m': 10., 'pedestrian_y_m': PEDESTRIAN_START_Y_M, 'pedestrian_exits': crosses,
                   'exit_tick': frame + 5, 'van_lo': [25., -5., 0.], 'van_hi': [28., -3., 2.], 'contact_before': False}
        checkpoint = {**initial, 'pedestrian_x_m': 10.1} if mismatch else initial
        window = {'window_id': case, 'route_id': f'calibration-{case}', 'seed': 0, 'episode_tick': frame,
                  'frame_id': frame, 'observation_sha256': canonical_sha256({'scripted_capture': case}),
                  'fast_candidates_sha256': canonical_sha256(bank), 'fast_choice_id': fast}
        row, trace = paired_fork(window, checkpoint, initial, bank, alternative)
        row.update(fast_contact_time_s=forecast_contact, occluded_cells=int(10 * obscured), corridor_cells=10,
                   alternative_origin='scripted_calibration_bank')
        windows.append(window)
        rows.append(row)
        branches[case] = trace
        receipts[case] = 'source_state_mismatch' if mismatch else 'scripted_detector_and_local_counterfactual'
    return _protocol(windows, 0, 20, .15, evidence='scripted_calibration'), rows, branches, receipts


def _straight_poses(speed, acceleration):
    stop_s = -speed / acceleration if acceleration < 0. else HORIZON_S
    seconds = (min(k * INTERVAL_S, stop_s) for k in range(1, round(HORIZON_S / INTERVAL_S) + 1))
    return [[speed * t + .5 * acceleration * t * t, 0., 0.] for t in seconds]


def calibration_audit(output, traces):
    """Prepare example cards with toy-raster evidence, never actual model ratings."""
    from .diagnostics_audit import build_audit_kit

    windows = [{'window_id': name, 'stratum': stratum} for name, stratum in (
        ('crossing-contact', 'contact'), ('clear-passage', 'safe_pass'),
        ('crossing-prevented', 'successful_intervention'), ('future-false-alarm', 'false_alarm'),
        ('future-late-reply', 'late_reply'), ('clear-without-explanation', 'no_explanation'))]
    selection = {'schema_version': 1, 'scope': 'diagnostic', 'blind_seed': 1404, 'windows': windows,
                 'note': 'Rendered scripted calibration examples, no model explanation or human assessment'}
    examples = (('crossing-contact', 'prevent-animated-crossing', 'fast', False),
                ('clear-passage', 'unchanged-safe-screen', 'fast', False),
                ('crossing-prevented', 'prevent-animated-crossing', 'alternative', True),
                ('clear-without-explanation', 'unchanged-safe-screen', 'alternative', None))
    raw = output / 'calibration-asset-source'
    raw.mkdir()
    write_json(output / 'audit-selection.json', selection)
    cards = [_calibration_card(raw, name, traces[fork], arm, explanation) for name, fork, arm, explanation in examples]
    with (output / 'audit-rows.jsonl').open('x', encoding='utf-8') as stream:
        for card in cards:
            stream.write(json.dumps(card, allow_nan=False, sort_keys=True) + '\n')
    report = build_audit_kit(selection, cards, raw, output / 'audit-packet')
    write_json(output / 'audit-packet-status.json', {'provenance': 'scripted_local_raster_demonstration',
                                                      'manual_review_performed': False, **report})


def _calibration_card(raw, name, trace, arm, explanation):
    baseline, chosen = trace['fast'], trace[arm]
    critical_gap = min(s['clearance_m_by_object']['pedestrian'] for s in baseline['samples'])
    has_contact = any('pedestrian' in s['contacts'] for s in baseline['samples'])
    decision_ns = 1_000_000_000
    finish_ns = decision_ns + 10_000_000
    apply_ns = decision_ns + 20_000_000
    start_ax = chosen['samples'][1]['applied_ax_mps2']
    text = ('Пешеход пересечёт полосу; выбран калибровочный тормоз.' if explanation else
            'Для демонстрации выполняется выбранная прямолинейная траектория.')
    statement = {'text': text, 'finished_ns': finish_ns, 'mentioned_object_ids': ['pedestrian'] if explanation else [],
                 'claims': [{'text': f'Исполняется траектория {chosen["trajectory_id"]}.',
                             'check': 'applied_trajectory', 'value': chosen['trajectory_id']}]}
    frames = [_render_example_frame(raw, name, trace['reconstructed_initial_state'], chosen['samples'][k])
              for k in (0, 20, 40)]
    return {'window_id': name, 'images_checked_mode_free': True, 'frames': frames, 'control_horizon_verified': True,
            'trajectory_ids': [trace['fast']['trajectory_id'], trace['alternative']['trajectory_id']],
            'objects': [{'object_id': 'pedestrian', 'label': 'пешеход', 'seen_in_observation': True,
                         'control_contact': has_contact, 'control_min_clearance_m': critical_gap}],
            'risk': None, 'decision_ns': decision_ns, 'deadline_ns': decision_ns + 300_000_000,
            'command': {'kind': 'trajectory', 'trajectory_id': chosen['trajectory_id'], 'applied_ns': apply_ns,
                        'steer': 0., 'throttle': max(start_ax, 0.) / MAX_THROTTLE_MPS2,
                        'brake': max(-start_ax, 0.) / MAX_BRAKE_MPS2},
            'explanation': statement if explanation is not None else None}


def _render_example_frame(raw, name, state, sample):
    import numpy as np
    from PIL import Image

    from reactive_box_raster import Box

    plant = OcclusionWireWorld('occluded-exit', session='toy.audit.example', approach='long')
    plant._van = Box(tuple(state['van_lo']), tuple(state['van_hi']), (65, 75, 110))
    plant._person_x, plant._person_y = sample['pedestrian_xy_ue_m']
    plant._ego.x_m, plant._ego.y_m = sample['ego_pose_xyz_rpy_ue'][:2]
    plant._ticks = sample['frame_id']
    front_bgra = plant.observe().bgra[CAMERA_NAMES.index('CAM_F0')]
    rgb = np.frombuffer(front_bgra, dtype=np.uint8).reshape(CAMERA_SHAPE)[..., 2::-1]
    path = raw / f'{name}-{sample["frame_id"]}.png'
    Image.fromarray(rgb).resize((384, 216), Image.Resampling.LANCZOS).save(path)
    return {'path': path.name, 'camera': 'front', 'relative_time_s': sample['offset_s'], 'sha256': file_sha256(path)}


def _save(output, protocol, rows, traces, receipts, *, protocol_already_written=False):
    if not protocol_already_written:
        write_json(output / 'protocol.json', protocol)
    report = trigger_report(protocol, rows)
    with (output / 'windows.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
    write_json(output / 'branch-traces.json', traces)
    write_json(output / 'receipt-status.json', receipts)
    write_json(output / 'trigger-report.json', report)
    fields = ('window_id', 'route_id', 'seed', 'frame_id', 'control_coverage', 'pair_coverage', 'outcome_change',
              'control_trajectory_id', 'alternative_trajectory_id', 'control_contact', 'alternative_contact',
              'control_min_clearance_m', 'alternative_min_clearance_m', 'clearance_change_m')
    with (output / 'paired-window-table.csv').open('x', newline='', encoding='utf-8') as stream:
        table = csv.DictWriter(stream, fieldnames=(*fields, 'evidence_receipt'), extrasaction='ignore')
        table.writeheader()
        for window in report['windows']:
            table.writerow({**window, 'evidence_receipt': receipts.get(window['window_id'])})
    print(json.dumps({'evidence': protocol['evidence'], 'planned_windows': report['planned_windows'],
                      'control_coverage': report['control_coverage'], 'pair_coverage': report['pair_coverage'],
                      'counterfactual_effect': report['counterfactual_effect'],
                      'receipt_counts': Counter(receipts.values())}, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--pilot-dir', type=Path, help='directory of native A driver *-trace.json receipts')
    source.add_argument('--calibrate', action='store_true', help='run the separately labelled scripted calibration')
    parser.add_argument('--calibration-audit', action='store_true', help='also render illustrative blind cards in calibration')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, nargs='+', default=DEFAULT_FRAMES)
    parser.add_argument('--periodic-stride-ticks', type=int, default=20)
    parser.add_argument('--periodic-phase-ticks', type=int, default=0)
    parser.add_argument('--max-periodic-rate-gap', type=float, default=.15)
    args = parser.parse_args(argv)
    try:
        if args.calibrate:
            args.output.mkdir()
            result = calibration()
            _save(args.output, *result)
            if args.calibration_audit:
                calibration_audit(args.output, result[2])
            return 0
        if args.calibration_audit:
            raise ValueError('--calibration-audit requires --calibrate')
        if len(set(args.frames)) != len(args.frames) or any(t < OBSERVATION_STRIDE_TICKS for t in args.frames):
            raise ValueError('frame selection must be distinct and after the local causal handover')
        sources = pilot_sources(args.pilot_dir)
        if not sources:
            raise ValueError('no eligible A receipts found in the pilot directory')
        protocol, records = recorded_protocol(sources, args.frames, args.periodic_phase_ticks,
                                              args.periodic_stride_ticks, args.max_periodic_rate_gap)
        trigger_report(protocol, [])  # reject invalid protocol before processing labels
        args.output.mkdir()
        write_json(args.output / 'protocol.json', protocol)
        _save(args.output, protocol, *replay_recorded(protocol, records), protocol_already_written=True)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'local forks: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
