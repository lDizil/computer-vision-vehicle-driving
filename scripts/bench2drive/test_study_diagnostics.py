"""Synthetic unit tests of study diagnostics; fixtures are not experiments."""

from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from study.diagnostics import _legacy_archive, _timing_files
from study.diagnostics_audit import STRATA, build_audit_kit, score_reviewers
from study.diagnostics_l2 import OFFSETS_S, l2_report
from study.diagnostics_timing import summarize_legacy_paced, summarize_timing, timing_comparison
from study.diagnostics_trigger import trigger_report


_A, _B, _C = 'a' * 64, 'b' * 64, 'c' * 64
_NS = 1_000_000_000
_PERIOD = 50_000_000


def _timing(mode):
    # Deliberately fake hardware flags test threshold gating, not model latency.
    meta = {'schema_version': 1, 'mode': mode, 'evidence': 'carla_sensor_replay', 'clock': 'monotonic_ns',
            'profile_id': 'synthetic-timing-test', 'workload_sha256': _A, 'input_hz': 20, 'input_frames': 20,
            'warmup_frames': 2, 'first_frame_id': 91, 'main_start_ns': _NS + 2 * _PERIOD,
            'main_end_ns': _NS + 20 * _PERIOD, 'max_capture_jitter_ms': 10, 'independent_tick': True,
            'wait_for_slow': False, 'real_models_verified': True, 'fast_model_sha256': _A,
            'controller_sha256': _A, 'slow_model_sha256': _B, 'run_configuration_sha256': _B, 'trace_sha256': _C,
            'equipment': {'os': 'linux', 'arch': 'amd64', 'cpu': 'test', 'gpu': 'test', 'ram_bytes': 4000, 'render': True},
            'resources': {'sampling_interval_s': .1, 'cpu_mean_pct': 100, 'gpu_mean_pct': 35,
                          'ram_peak_bytes': 2000, 'vram_peak_bytes': 400}}
    rows = []
    for i in range(20):
        capture = _NS + i * _PERIOD
        frame_id = 91 + i
        command = {'kind': 'new_plan' if i % 2 == 0 else 'held', 'applied_ns': capture + 5_000_000,
                   'id': f'command-{i // 2}', 'source_frame_id': frame_id - i % 2}
        rows.append({'frame_id': frame_id, 'capture_ns': capture, 'sim_time_s': 5. + i / 20,
                     'delivery_ns': capture + 1_000_000, 'fast_ready_ns': capture + 3_000_000,
                     'trigger': 'disabled' if mode == 'A' else 'not_triggered', 'slow': None, 'command': command})
    return meta, rows


def _launch(row, *, duration_ms, verdict, status):
    row['trigger'] = 'launched'
    start = row['fast_ready_ns']
    row['slow'] = {'start_ns': start, 'end_ns': None if duration_ms is None else start + duration_ms * 1_000_000,
                   'deadline_ns': start + 300_000_000, 'arbiter': verdict, 'status': status}


class TimingTest(unittest.TestCase):
    def test_denominators_include_busy_and_timeout_but_not_warmup(self):
        fast, hybrid = _timing('A'), _timing('D')
        rows = hybrid[1]
        _launch(rows[2], duration_ms=70, status='usable', verdict='vetoed')
        rows[3]['trigger'] = 'busy'
        _launch(rows[12], duration_ms=None, status='timeout', verdict='not_evaluated')
        rows[13]['trigger'] = 'busy'
        rows[5]['trigger'] = 'visibility_cooldown'
        rows[6]['trigger'] = 'overlap_cooldown'
        report = timing_comparison(fast, hybrid)
        self.assertTrue(report['qualifying_comparison'])
        self.assertEqual(report['criteria']['slow_latency_p95']['observed'], 70.)
        self.assertEqual(report['criteria']['slow_launch_fraction']['observed'], 2 / 18)
        self.assertEqual(report['criteria']['new_fast_command_interval_p95']['observed'], 100.)
        metrics = report['arms'][1]['metrics']
        self.assertEqual(metrics['slow_usable_within_300ms_per_launch']['fraction'], .5)
        self.assertEqual(metrics['slow_busy_per_input']['fraction'], 2 / 18)
        self.assertEqual(metrics['slow_visibility_cooldown_per_input']['fraction'], 1 / 18)
        self.assertEqual(metrics['slow_overlap_cooldown_per_input']['fraction'], 1 / 18)
        self.assertEqual(metrics['slow_timeout_per_launch']['denominator'], 2)
        self.assertEqual(metrics['new_fast_interval_ms']['samples'], 8)

    def test_break_in_pacing_does_not_get_qualified(self):
        fast, hybrid = _timing('A'), _timing('D')
        hybrid[0]['main_end_ns'] += _PERIOD
        with self.assertRaisesRegex(ValueError, 'span exactly'):
            timing_comparison(fast, hybrid)
        hybrid[0]['main_end_ns'] -= _PERIOD
        hybrid[0]['workload_sha256'] = _B
        report = timing_comparison(fast, hybrid)
        self.assertFalse(report['matched_workload_and_equipment'])
        self.assertEqual(report['criteria']['slow_launch_fraction']['status'], 'not_qualified')

    def test_absent_frame_is_not_counted_as_no_trigger(self):
        profile, rows = _timing('D')
        del rows[3]  # held tick; no later source is lost
        report = summarize_timing(profile, rows)
        self.assertIn('incomplete_frame_log', report['qualification_blockers'])
        self.assertEqual(report['coverage']['missing_main_rows'], 1)
        launch = report['metrics']['slow_launched_per_input']
        self.assertEqual((launch['denominator'], launch['unresolved'], launch['fraction']), (18, 1, None))

    def test_duplicate_plan_and_overlapping_calls_fail(self):
        profile, rows = _timing('D')
        rows[3]['command']['kind'] = 'new_plan'
        with self.assertRaisesRegex(ValueError, 'earlier Fast plan'):
            summarize_timing(profile, rows)
        rows[3]['command']['kind'] = 'held'
        _launch(rows[2], duration_ms=70, status='usable', verdict='not_applied')
        _launch(rows[3], duration_ms=50, status='usable', verdict='not_applied')
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            summarize_timing(profile, rows)

    def test_old_plant_reports_only_observable_counts(self):
        result = summarize_legacy_paced(_legacy_trace())
        self.assertEqual(result['qualification_status'], 'not_qualified')
        self.assertEqual(result['command_counts']['watchdog_brake'], 1)
        self.assertIsNone(result['slow_launch_fraction'])
        self.assertTrue(result['outcome']['any_contact'])

    def test_timing_input_and_legacy_members_are_hash_bound(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            meta, frames = path / 'profile.json', path / 'frames.jsonl'
            profile, rows = _timing('A')
            frames.write_text('\n'.join(map(json.dumps, rows)) + '\n')
            profile['trace_sha256'] = sha256(frames.read_bytes()).hexdigest()
            meta.write_text(json.dumps(profile))
            self.assertEqual(len(list(_timing_files(meta, frames)[1])), len(rows))
            frames.write_bytes(frames.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                _timing_files(meta, frames)

            raw = json.dumps(_legacy_trace()).encode()
            digest = sha256(raw).hexdigest()
            for archive, valid in ((path / 'valid.zip', True), (path / 'invalid.zip', False)):
                with ZipFile(archive, 'w') as dest:
                    sums = []
                    for scene in ('occluded-exit', 'occluded-hold'):
                        for mode in ('fast', 'forward-surface-lab'):
                            name = f'reports/hybrid-pace-intent-v24/v24/wall-{scene}-{mode}.json'
                            sums.append(f'{digest if valid else _B}  {name}')
                            dest.writestr(name, raw)
                    dest.writestr('SHA256SUMS', '\n'.join(sums))
                if valid:
                    self.assertEqual(len(_legacy_archive(archive)), 4)
                else:
                    with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                        _legacy_archive(archive)


def _legacy_trace():
    return {'schema': 'mv-paced-handover-v1', 'branch': 'test', 'mode': 'fast',
            'metrics': {'wall_elapsed_s': 1.0, 'termination': 'contact',
                        'first_contact_us': 800_000, 'progress_m': 5.0, 'reached_goal': False},
            'ticks': [{'issued_wall_s': 0.1, 'applied': {'source': 'new_bound_reply'}},
                      {'issued_wall_s': 0.2, 'applied': {'source': 'watchdog_brake'}}],
            'captures': [{'dispatch': 'submitted', 'admission': 'accepted'}]}


class TriggerTest(unittest.TestCase):
    def test_matched_decisions_and_state_coverage(self):
        protocol, rows = _trigger_inputs()
        result = trigger_report(protocol, rows)
        self.assertEqual(result['methods']['contact']['confusion'], dict(TP=1, FP=1, TN=0, FN=1))
        self.assertEqual(result['methods']['contact_or_occlusion']['confusion'], dict(TP=2, FP=1, TN=0, FN=0))
        self.assertEqual(result['methods']['periodic']['confusion'], dict(TP=1, FP=1, TN=0, FN=1))
        self.assertEqual(result['control_coverage'], {'matched': 4, 'missing_window': 1})
        self.assertEqual(result['pair_coverage'], {'matched': 2, 'alternative_state_mismatch': 1,
                                                    'no_alternative_selected': 1, 'missing_window': 1})
        self.assertEqual(result['counterfactual_effect'], {'prevented': 1, 'introduced': 1})
        method = result['methods']['contact_or_occlusion']
        self.assertEqual(method['true_positive_with_on_time_reply']['numerator'], 1)
        self.assertIsNone(method['true_positive_with_on_time_reply']['fraction'])
        self.assertEqual(method['true_positive_with_on_time_reply']['unresolved'], 1)
        self.assertEqual(result['windows'][0]['clearance_change_m'], 1.5)

    def test_unknown_occlusion_not_treated_as_zero(self):
        protocol, rows = _trigger_inputs()
        self.assertIsNone(trigger_report(protocol, rows)['windows'][3]['triggered']['contact_or_occlusion'])
        del rows[0]['fast_contact_time_s']
        with self.assertRaisesRegex(ValueError, 'launch, bounded response'):
            trigger_report(protocol, rows)


def _trigger_inputs():
    windows = [{'window_id': f'k{i}', 'route_id': '3255', 'seed': 0, 'frame_id': 90 + i, 'episode_tick': i,
                'observation_sha256': _A, 'fast_candidates_sha256': _B, 'fast_choice_id': 'go'} for i in range(5)]
    protocol = {'schema_version': 1, 'scope': 'diagnostic', 'horizon_s': 2.5, 'occluded_ratio_threshold': .35,
                'corridor_spec_sha256': _B, 'corridor_rule': 'Synthetic corridor fixture only',
                'periodic_stride_ticks': 2, 'periodic_phase_ticks': 0, 'max_periodic_rate_gap': .1, 'windows': windows}
    rows = []
    for i, win in enumerate(windows[:4]):
        row = {**win, 'decision_state_sha256': _A, 'fast_contact_time_s': .5 if i in (0, 2) else None,
               'occluded_cells': None if i == 3 else 4 if i == 1 else 0,
               'corridor_cells': None if i == 3 else 10}
        contact = i < 2
        control = {**win, 'initial_state_sha256': _A, 'covered_s': 2.5, 'complete': True,
                   'requested_control_followed': True, 'contact': contact,
                   'min_clearance_m': -.25 if contact else 1.25, 'applied_trajectory_id': 'go'}
        row['fast_replay'] = control
        if i < 3:
            row['alternative_id'] = 'yield'
            row['alternative_replay'] = {**control, 'initial_state_sha256': _C if i == 1 else _A,
                                         'applied_trajectory_id': 'yield', 'contact': not contact,
                                         'min_clearance_m': 1.25 if contact else -.25}
        if i == 0:
            row['runtime'] = {'contact': {**win, 'launched': True, 'on_time_usable': True, 'selected_id': 'yield'},
                              'contact_or_occlusion': {**win, 'launched': True, 'on_time_usable': True,
                                                       'selected_id': 'yield'}}
        rows.append(row)
    return protocol, rows


@unittest.skipUnless(find_spec('PIL'), 'audit image scrub requires Pillow')
class AuditTest(unittest.TestCase):
    def test_blind_zip_hides_mode_metadata_and_keeps_forms_independent(self):
        from PIL import Image, PngImagePlugin

        with TemporaryDirectory() as temp:
            path = Path(temp)
            image = path / 'Mode-D.png'
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text('source', 'full hybrid')
            Image.new('RGB', (32, 32)).save(image, pnginfo=metadata)
            protocol = {'schema_version': 1, 'scope': 'diagnostic', 'blind_seed': 7,
                        'windows': [{'window_id': f'mode-d-{i}', 'stratum': stratum} for i, stratum in enumerate(STRATA)]}
            row = _audit_row(image)
            report = build_audit_kit(protocol, [row], path, path / 'out')
            build_audit_kit(protocol, [row], path, path / 'repeat')
            self.assertEqual((path / 'out' / 'reviewer-kit.zip').read_bytes(),
                             (path / 'repeat' / 'reviewer-kit.zip').read_bytes())
            self.assertEqual(report['card_count'], 1)
            self.assertEqual(report['manual_status'], 'pending_two_independent_reviewers')
            self.assertEqual(report['automatic_log_consistency']['critical_object_mention_recall']['fraction'], 1.)
            reference = json.loads((path / 'out' / 'private-reference.json').read_text())
            self.assertEqual(reference['missing_windows'], [f'mode-d-{i}' for i in range(1, 6)])
            with ZipFile(path / 'out' / 'reviewer-kit.zip') as archive:
                self.assertNotIn('private-reference.json', archive.namelist())
                cards = json.loads(archive.read('cards.json'))
                self.assertEqual(cards[0]['explanation'], '[скрыто]: pedestrian.')
                self.assertNotIn('mode-d', archive.read('cards.json').decode().lower())
                asset = cards[0]['frames'][0]['asset']
                self.assertNotIn(b'full hybrid', archive.read(asset))
                self.assertEqual(sha256(archive.read(asset)).hexdigest(), cards[0]['frames'][0]['sha256'])
                first, second = [json.loads(archive.read(f'reviewer-{n}.json')) for n in (1, 2)]
            first['reviewer_id'], second['reviewer_id'] = 'alice', 'bob'
            self.assertEqual(score_reviewers(reference, first, second)['status'], 'no_overlapping_ratings')
            for form in (first, second):
                rating = form['ratings'][0]
                rating.update(critical_object_mentioned=True, mentioned_critical_object_ids=['obj1'], timely=True)
                rating['claims'][0]['verifiable'] = True
            first['ratings'][0]['claims'][0]['matches_evidence'] = True
            second['ratings'][0]['claims'][0]['matches_evidence'] = False
            scored = score_reviewers(reference, first, second)
            self.assertEqual(scored['status'], 'assessed')
            agreement = scored['agreement_before_reconciliation']
            self.assertEqual(agreement['timely']['exact_agreement']['fraction'], 1.)
            self.assertIsNone(agreement['timely']['cohen_kappa'])
            self.assertEqual(agreement['claim_matches_evidence']['exact_agreement']['fraction'], 0.)

    def test_audit_rules_reject_mismatch_and_out_of_sample(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            protocol = {'schema_version': 1, 'scope': 'diagnostic', 'blind_seed': 7,
                        'windows': [{'window_id': f'w{i}', 'stratum': stratum} for i, stratum in enumerate(STRATA)]}
            with self.assertRaisesRegex(ValueError, 'outside the prespecified'):
                build_audit_kit(protocol, [{'window_id': 'other'}], path, path / 'out')


def _audit_row(path):
    return {'window_id': 'mode-d-0', 'images_checked_mode_free': True, 'decision_ns': 1,
            'deadline_ns': _NS, 'trajectory_ids': ['route1', 'route2'], 'control_horizon_verified': True,
            'objects': [{'object_id': 'obj1', 'seen_in_observation': True, 'label': 'pedestrian',
                         'control_contact': False, 'control_min_clearance_m': .9},
                        {'object_id': 'obj2', 'seen_in_observation': True, 'label': 'bicycle',
                         'control_contact': False, 'control_min_clearance_m': 1.}],
            'command': {'kind': 'trajectory', 'trajectory_id': 'route1', 'applied_ns': 40_000_000,
                        'steer': 0., 'brake': .4, 'throttle': 0.}, 'risk': {'value': .75, 'units': 'score'},
            'frames': [{'path': path.name, 'camera': 'front', 'relative_time_s': 0.,
                        'sha256': sha256(path.read_bytes()).hexdigest()}],
            'explanation': {'text': 'Full hybrid: pedestrian.', 'mentioned_object_ids': ['obj1'],
                            'claims': [{'text': 'pedestrian visible', 'check': 'object_observed', 'value': 'obj1'}],
                            'finished_ns': 30_000_000}}


class L2Test(unittest.TestCase):
    def test_exact_grid_and_same_world_origin(self):
        window = {'window_id': 'w0', 'observation_sha256': _A, 'coordinate_frame_sha256': _B}
        protocol = {'schema_version': 1, 'scope': 'diagnostic', 'reference_source': 'test exact grid',
                    'reference_sha256': _C, 'coordinate_system': 'local east/north SI',
                    'windows': [window, {**window, 'window_id': 'w1'}, {**window, 'window_id': 'w2'}]}
        points = [{'t_s': t, 'x_m': 3., 'y_m': 4.} for t in OFFSETS_S]
        row = {**window, 'prediction': {'coordinate_frame_sha256': _B, 'points': points},
               'reference': {'coordinate_frame_sha256': _B, 'points': [{**p, 'x_m': 0., 'y_m': 0.} for p in points],
                             'source_sha256': _C}}
        altered = deepcopy(row)
        altered['window_id'] = 'w1'
        altered['reference']['coordinate_frame_sha256'] = _C
        result = l2_report(protocol, [row, altered])
        self.assertEqual(result['all_offsets'], {'samples': 5, 'mean_l2_m': 5.})
        self.assertEqual(result['coverage_by_reason'], {'paired': 1, 'missing_window': 1, 'coordinate_frame_mismatch': 1})
        row['prediction']['points'][1]['t_s'] = 1.01
        with self.assertRaisesRegex(ValueError, 'exact prespecified timestamp'):
            l2_report(protocol, [row])


if __name__ == '__main__':
    unittest.main()
