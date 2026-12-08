"""Synthetic provenance, counterfactual and timing regressions; no simulator launch."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from scripts.bench2drive.study.diagnostics_io import read_json
from scripts.bench2drive.study.diagnostics_trigger import trigger_report

from scripts.webots.reports import (_check_fork, _late_audit_reply, _state_digest, build_audit, freeze_trigger_sample, load_worker,
                                    runtime, summarize_attempt, trigger_inputs)


BASE = 1_000_000_000
PERIOD = 50_000_000
DIGEST = 'd' * 64
SENSOR = 'a' * 64
BANK = 'b' * 64
WORKLOAD = 'c' * 64


def tick(frame, kind='protective', origin='protective', source=None):
    capture = BASE + (frame - 1) * PERIOD
    actuator = {'throttle': .2 if kind == 'new_plan' else 0.,
                'brake': .4 if kind != 'new_plan' else 0., 'steer_rad': 0., 'gear': 1}
    command = {'kind': kind, 'values': [actuator['throttle'], actuator['brake'], 0.], 'id': f'cmd{frame}',
               'source_frame_id': source, 'origin': origin, 'applied_ns': capture + 30_000_000}
    return {'frame_id': frame, 'sim_time_s': frame*.05, 'capture_ns': capture, 'command': command,
            'command_applied': True, 'actuator': actuator, 'actuator_readback': actuator.copy(),
            'next_sensor': {'frame_id': frame+1}, 'observation_sha256': DIGEST, 'camera_sha256': {'CAM_F0': SENSOR}}


def worker(row, mode, choice='go', trigger='not_triggered'):
    frame = row['frame_id']
    capture = row['capture_ns']
    wire = format(frame, '064x')
    row.update(wire_sha256=wire, wire_exchange_ns={'opened': capture + 100_000, 'received': capture + 29_000_000})
    throttle, brake, steer = row['command']['values']
    item = {'frame': frame, 'source_sha256': wire, 'study_mode': mode, 'trigger': trigger,
            'fast_choice_id': 'go', 'selected_id': choice, 'fast_candidates_sha256': BANK, 'control': [steer, throttle, brake],
            'fast_ready_s': (capture + 2_000_000)/1e9, 'worker_received_s': (capture + 1_000_000)/1e9,
            'status': 'candidate', 'fast_contact_time_s': None, 'occluded_cells': 4, 'corridor_cells': 10}
    return (frame, wire), item


def profile(count, *, mode='D', independent=True, warmup=0):
    return {'scope': 'webots_local', 'schema_version': 1, 'profile_id': 'fixed20-local', 'mode': mode,
            'independent_tick': independent, 'workload_sha256': WORKLOAD, 'wait_for_slow': not independent,
            'input_hz': 20, 'first_frame_id': 1, 'input_frames': count, 'warmup_frames': warmup,
            'main_start_ns': BASE + PERIOD * warmup, 'main_end_ns': BASE + PERIOD * count}


def write_rows(path, rows):
    path.write_text(''.join(f'{json.dumps(row)}\n' for row in rows), encoding='utf-8')


def write_doc(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def route(path, mode='A', *, actor=True, frames=4):
    path.mkdir()
    trace = [tick(i, 'new_plan', 'fast', i) for i in range(1, frames+1)]
    events = dict(worker(r, mode, trigger='disabled' if mode == 'A' else 'not_triggered') for r in trace)
    write_doc(path/'attempt.json', {'route_id': 'test-route', 'seed': 7, 'mode': mode, 'attempt': 1})
    write_doc(path/'timing-profile.json', profile(frames, mode=mode, independent=False))
    write_rows(path/'trace.jsonl', trace)
    (path/'worker.log').write_text(''.join(f'MV_FRAME_TRACE {json.dumps(r)}\n' for r in events.values()), encoding='utf-8')
    ground = [referee(i, actor=actor, goal=i == frames) for i in range(1, frames+1)]
    write_rows(path/'referee.jsonl', ground)
    return trace, events, ground


def referee(frame, *, actor=True, goal=False):
    rot = [1.,0.,0.,0.,1.,0.,0.,0.,1.]
    speed = [0.] * 6
    body = {'actor_id': 'ped-01', 'type': 'pedestrian', 'position_enu_m': [2., 4., 0.],
            'rotation_enu': rot, 'velocity_enu': speed, 'clearance_m': 2.4}
    ego = {'position_enu_m': [frame*.1, 0., 0.], 'rotation_enu': rot, 'velocity_enu': speed}
    return {'frame_id': frame, 'sim_time_s': frame*.05, 'scenario_state': {'phase_ticks': frame}, 'ego': ego,
            'actors': [body] if actor else [], 'contacts': [], 'terminal_status': 'goal' if goal else None}


class WebotsRuntimeTest(TestCase):
    def test_exact_input_denominator_and_primary_vs_fallback(self):
        frames = [tick(1, 'new_plan', 'fast', 1), tick(2, 'new_plan', 'slow', 2), tick(3), tick(4), tick(5), tick(6)]
        k1, w1 = worker(frames[0], 'D')
        k2, w2 = worker(frames[1], 'D', 'yield', 'launched')
        w2.update(slow_request_id='req-2', slow_start_s=1.054, slow_finished_s=1.066, slow_submitted_s=1.053,
                  slow_deadline_s=1.100, slow_disposition='applied', slow_proposed_id='yield', slow_result='advised',
                  safety_veto='applied', lease={'expires_s': 1.100, 'status': 'candidate', 'control': [0., 0., 0.],
                                                'selected_id': 'go'})
        k3, w3 = worker(frames[2], 'D', trigger='launched')
        w3.update(slow_request_id='req-3', slow_submitted_s=1.104, slow_deadline_s=1.400, worker_status='slow_wait_expired')
        k4, w4 = worker(frames[3], 'D', trigger='busy')
        frames[4]['status'] = 'unserved_or_late'
        frames[5]['wire_sha256'] = 'e'*64  # Dispatched but the log receipt is absent, not a proved no-launch.
        done = {'req-3': {'request_id': 'req-3', 'status': 'returned', 'start_s': 1.107, 'end_s': 1.510}}
        report, requests, _ = summarize_attempt(frames, ({k1:w1,k2:w2,k3:w3,k4:w4}, {}, done, []), 'D', profile(6, warmup=1))
        self.assertEqual(report['timing_profile']['qualification'], 'independent_local_1x')
        self.assertEqual(report['slow_launches_per_all_input_ticks']['denominator'], 5)
        self.assertEqual(report['slow_launches_per_all_input_ticks']['numerator'], 2)
        self.assertIsNone(report['slow_launches_per_all_input_ticks']['fraction'])
        self.assertEqual(report['slow_launches_per_all_input_ticks']['unknown'], 1)
        self.assertEqual(report['counts']['slow_commands_applied'], 1)
        self.assertAlmostEqual(report['timing_ms']['slow_received_inference_ms']['p95'], 403.)
        self.assertEqual(requests[0]['status'], 'usable')
        self.assertEqual(requests[1]['status'], 'late_response')
        self.assertEqual(report['usable_slow_within_300ms_per_launch']['fraction'], .5)
        self.assertEqual(report['trigger_dispositions']['busy'], 1)

    def test_wall_lateness_and_actuator_not_equated_with_sim_time(self):
        a = tick(1, 'new_plan', 'fast', 1)
        b = tick(2, 'new_plan', 'fast', 2)
        keys = dict((worker(a, 'A', trigger='disabled'), worker(b, 'A', trigger='disabled')))
        b['actuator_readback']['throttle'] = 0.
        slow_sim_clock_on_a = profile(2, mode='A')
        slow_sim_clock_on_a['main_end_ns'] += PERIOD
        report, _, cmd = summarize_attempt([a, b], (keys, {}, {}, []), 'A', slow_sim_clock_on_a)
        self.assertEqual(report['timing_profile']['qualification'], 'independent_unqualified')
        self.assertFalse(cmd[1]['new_bank'])
        self.assertIsNone(report['timing_ms']['new_fast_interval_ms']['p95'])
        self.assertFalse(cmd[1]['physical_actuator_receipt'])

    def test_same_bank_revision_is_not_a_new_fast_command(self):
        a = tick(1, 'new_plan', 'fast', 1)
        b = tick(2, 'same_plan_revision', 'slow', 1)
        b['command']['values'] = [.0,.4,.0]
        key, receipt = worker(a, 'D', trigger='launched')
        receipt.update(slow_request_id='r', slow_submitted_s=1.003, slow_deadline_s=1.100)
        review = {'frame': 1, 'source_sha256': key[1], 'study_mode': 'D', 'status': 'candidate', 'selected_id': 'yield',
                  'control': [0., 0., .4], 'slow_request_id': 'r', 'fast_choice_id': 'go', 'review_status': 'authority_offered',
                  'expires_s': 1.10, 'slow_start_s': 1.005, 'slow_finished_s': 1.065, 'slow_result': 'advised'}
        report, calls, actuations = summarize_attempt([a,b], ({key:receipt}, {key:[review]}, {}, []), 'D', profile(2))
        self.assertEqual(report['counts']['new_fast_banks_with_application_time'], 1)
        self.assertEqual(report['counts']['slow_commands_applied'], 1)
        self.assertFalse(actuations[1]['new_bank'])
        self.assertEqual(calls[0]['arbiter'], 'applied')

    def test_artifact_tamper_rejected_by_attempt_digest(self):
        with TemporaryDirectory() as temp:
            a = Path(temp)/'A'
            route(a)
            result, _ = runtime([a])
            self.assertEqual(result['arms'][0]['official_thresholds_status'], 'not_applicable')
            identity = read_json(a/'attempt.json')
            identity['artifacts'] = {'trace.jsonl': DIGEST}
            write_doc(a/'attempt.json', identity)
            with self.assertRaisesRegex(ValueError, 'modified'):
                runtime([a])


class WebotsEvidenceTest(TestCase):
    def test_nominal_future_is_not_counterfactual(self):
        with TemporaryDirectory() as temp:
            attempt = Path(temp)/'A'
            _t, _w, ref = route(attempt)
            ref[2]['contacts'] = [{'actor_id': 'ped-01', 'type': 'pedestrian', 'points_enu_m': [[1.,2.,3.]]}]
            write_rows(attempt/'referee.jsonl', ref)
            cfg = {'schema_version': 1, 'frames': [1, 99], 'attempt_sources': [
                {'attempt_key': 'a', 'path': str(attempt), 'route_id': 'test-route', 'seed': 7}],
                'occluded_ratio_threshold': .35, 'periodic_phase_ticks': 1, 'periodic_stride_ticks': 20,
                'max_periodic_rate_gap': .15, 'corridor_rule': 'known fraction on test corridor',
                'corridor_spec_sha256': DIGEST}
            fixed, provided, sources = freeze_trigger_sample(cfg)
            verified, status = trigger_inputs(fixed, provided, sources, [])
            result = trigger_report(fixed, verified)
            self.assertEqual(result['planned_windows'], 2)
            self.assertEqual(result['control_coverage'], {'missing': 1, 'missing_window': 1})
            self.assertEqual(result['methods']['contact_or_occlusion']['label_and_decision_pairs'], 0)
            self.assertEqual(status['test-route/seed7/f1'], 'missing_matched_fork')

    def test_fork_checks_complete_clock_state_and_applied_candidate(self):
        with TemporaryDirectory() as temp:
            attempt = Path(temp)/'A'
            trace, _w, ref = route(attempt, frames=51)
            window = {'route_id': 'test-route', 'seed': 7, 'frame_id': 1, 'observation_sha256': DIGEST,
                      'fast_candidates_sha256': BANK}
            state = _state_digest(ref[0])
            missing = _check_fork(attempt, window, state, 'go')
            self.assertFalse(missing['complete'])
            self.assertNotIn('contact', missing)
            for r in trace[:-1]:
                r['fork_execution'] = {'candidate_id': 'go', 'source_frame_id': 1, 'tracking_verified': True}
            write_rows(attempt/'trace.jsonl', trace)
            matched = _check_fork(attempt, window, state, 'go')
            self.assertEqual((matched['covered_s'], matched['contact'], matched['min_clearance_m']), (2.5, False, 2.4))
            moved = deepcopy(ref)
            moved[0]['ego']['position_enu_m'][1] += .2
            write_rows(attempt/'referee.jsonl', moved)
            altered = _check_fork(attempt, window, state, 'go')
            self.assertFalse(altered['complete'])
            self.assertNotEqual(altered['initial_state_sha256'], state)

    def test_calculated_card_reuses_real_capture_not_filename_or_overlay(self):
        from PIL import Image, PngImagePlugin

        with TemporaryDirectory() as temp:
            path = Path(temp)
            a = path/'A'
            route(a)
            (a/'images').mkdir()
            image = a/'images'/'explains Mode D.png'
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text('experiment', 'Mode D')
            Image.new('RGB', (32, 24), (10, 70, 130)).save(image, pnginfo=metadata)
            image_meta = {'path': image.relative_to(a).as_posix(), 'frame_id': 1, 'observation_sha256': DIGEST,
                          'camera_sha256': SENSOR, 'camera': 'CAM_F0', 'unannotated': True,
                          'sha256': sha256(image.read_bytes()).hexdigest()}
            write_rows(a/'images.jsonl', [image_meta])
            selected = {'schema_version': 1, 'blind_seed': 80, 'windows': [
                {'window_id': name, 'stratum': tag, **({'attempt': str(a),'frame_id':1} if tag == 'safe_pass' else {})}
                for name, tag in enumerate(('contact','safe_pass','successful_intervention',
                                             'false_alarm','late_reply','no_explanation'), 1)]}
            for w in selected['windows']:
                w['window_id'] = 'route-mode-a-' + str(w['window_id'])
            result = build_audit(selected, path/'audit')
            self.assertEqual(result['card_count'], 1)
            self.assertEqual(result['manual_ratings'], 0)
            self.assertEqual(result['coverage_by_stratum']['contact']['prepared'], 0)
            with ZipFile(path/'audit'/'audit-packet'/'reviewer-kit.zip') as archive:
                cards = json.loads(archive.read('cards.json'))
                self.assertEqual(cards[0]['objects'][0]['object_id'], 'ped-01')
                self.assertEqual(cards[0]['explanation'], None)
                self.assertNotIn(b'Mode D', archive.read(cards[0]['frames'][0]['asset']))
                self.assertIn('reviewer-2.json', archive.namelist())
            write_rows(a/'images.jsonl', [{**image_meta, 'camera_sha256': 'e'*64}])
            result = build_audit(selected, path/'tampered')
            self.assertEqual(result['card_count'], 0)
            self.assertIn('sidecar', result['receipt_status_missing']['route-mode-a-2'])

    def test_duplicate_worker_completion_is_rejected(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)/'worker.log'
            p.write_text('MV_SLOW_COMPLETION {"request_id":"x"}\n' * 2, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate request_id'):
                load_worker(p)


def test_audit_late_answer_requires_return_after_the_bound_deadline():
    start={'study_mode':'D','trigger':'launched','slow_request_id':'window-1','slow_deadline_s':1.3}
    done={'request_id':'window-1','status':'returned','end_s':1.5}
    assert _late_audit_reply(start,[],done,'D')
    assert not _late_audit_reply(start,[],None,'D')
    assert not _late_audit_reply(start,[],{**done,'end_s':1.3},'D')
    assert not _late_audit_reply(start,[],{**done,'request_id':'stale'},'D')
