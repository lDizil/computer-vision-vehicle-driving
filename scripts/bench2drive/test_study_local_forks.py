"""Check physical calibration and genuine source binding on the small local plant."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from carla_wire import ControlReply
from reactive_occlusion_world import OcclusionWireWorld
from reactive_wire_world import OBSERVATION_STRIDE_TICKS, _Vehicle, _describe, _touches_footprint
from study.diagnostics_io import read_json, read_rows
from study.diagnostics_trigger import trigger_report
from study.local_forks import (HORIZON_TICKS, _signed_clearance, _straight_poses, calibration, execute,
                               frozen_state, main, pilot_sources, recorded_protocol, replay_prefix, replay_recorded)


def _pilot_capture():
    world = OcclusionWireWorld('occluded-exit', session='tests.local.forks', approach='long')
    world._ego.x_m, world._ego.speed_mps = -2.5, 5.
    world._approach = replace(world._approach, exit_tick=world._approach.exit_tick + OBSERVATION_STRIDE_TICKS + 10,
                              deadline_ticks=world._approach.deadline_ticks + OBSERVATION_STRIDE_TICKS)
    lead = world.observe()
    world.apply_reply(lead, ControlReply(lead.stamp, lead.sha256, 'candidate', (0., 0., 0.)))
    packet = world.observe()
    start = _describe(packet)
    bank = [('maintain', .5, _straight_poses(5., 0.)), ('brake', .5, _straight_poses(5., -2.4))]
    digest = sha256(json.dumps(bank, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    worker = {'source_sha256': packet.sha256, 'frame': packet.stamp.frame, 'fast_choice_id': 'maintain',
              'fast_candidates_sha256': digest, 'fast_eligible_ids': ['maintain', 'brake'],
              'fast_contact_time_s': None, 'occluded_cells': 30, 'corridor_cells': 100,
              'plan_reference_pose': {'x': 0., 'y': 0., 'heading': 0.}, 'candidate_poses': [
                  {'candidate_id': name, 'interval_s': dt, 'ego_poses': poses} for name, dt, poses in bank]}
    state = frozen_state(world)
    row = {'observation': start, 'reply': {key: start[key] for key in ('session', 'frame', 'sim_us', 'source_sha256')},
           'applied_ticks': OBSERVATION_STRIDE_TICKS, 'retired_reason': None, 'worker': worker, 'fork_initial_state': state}
    row['reply'].update(status='candidate', control=[0., 0., 0.])
    return {'scene': 'occluded-exit', 'mode': 'A', 'exit_shift_ticks': 10, 'seed': 0, 'trace': [row]}


class CounterfactualTest(unittest.TestCase):
    def test_symmetric_contact_reduction_introduction_and_exact_horizon(self):
        protocol, rows, logs, status = calibration()
        report = trigger_report(protocol, rows)
        self.assertEqual(report['pair_coverage'], {'matched': 3, 'control_state_mismatch': 1})
        self.assertEqual(report['counterfactual_effect'], {'prevented': 1, 'introduced': 1, 'both_clear': 1})
        a = logs['prevent-animated-crossing']
        self.assertAlmostEqual(a['fast']['min_clearance_m'], -1.225)
        self.assertGreater(a['alternative']['min_clearance_m'], 1.05)
        self.assertEqual(a['fast']['first_contact_objects'], ['pedestrian'])
        self.assertGreater(len(a['fast']['samples']), 1)
        for arm in ('fast', 'alternative'):
            self.assertEqual(len(a[arm]['samples']), HORIZON_TICKS + 1)
            self.assertEqual(a[arm]['samples'][-1]['offset_s'], 2.5)
        self.assertEqual(a['fast']['samples'][0], a['alternative']['samples'][0])
        self.assertEqual(logs['mismatched-checkpoint']['fast']['samples'], [])
        self.assertEqual(status['mismatched-checkpoint'], 'source_state_mismatch')

    def test_out_of_controller_scope_does_not_supply_contact_label(self):
        _, _, logs, _ = calibration()
        initial = logs['prevent-animated-crossing']['reconstructed_initial_state']
        for traj, command, error in (
                ((.5, [[3., 1., 0.]] * 5), None, 'outside_straight_local_controller_scope'),
                ((.5, [[2.5, 0., 0.]] * 1), None, 'insufficient_exact_horizon'),
                ((.5, _straight_poses(5., 0.)), [0., 1., 0.], 'original_fast_control_mismatch')):
            with self.subTest(error):
                outcome, _ = execute(initial, traj, command)
                self.assertEqual(outcome['reason'], error)
                self.assertFalse(outcome['requested_control_followed'])
                self.assertNotIn('contact', outcome)

    def test_signed_gap_handles_diagonal_clearance_and_rotation(self):
        ego = _Vehicle()
        self.assertAlmostEqual(_signed_clearance(ego, 5.5, 2.3, .5, .5), (1.5**2 + .85**2)**.5)
        self.assertLess(_signed_clearance(ego, 1., 0., .5, .5), 0.)
        ego.yaw_rad = .7
        for x, y in ((1.7, 1.), (2.1, 2.7), (0., 4.), (-1., 3.)):
            self.assertEqual(_signed_clearance(ego, x, y, .2, .5) <= 0., _touches_footprint(ego, x, y, .2, .5))

    def test_local_capture_and_bank_are_reverified_before_outcomes(self):
        run = _pilot_capture()
        self.assertEqual(replay_prefix(run, [10]), {10: run['trace'][0]['fork_initial_state']})
        altered = deepcopy(run)
        altered['trace'][0]['observation']['pixel_sha256'] = '0' * 64
        self.assertEqual(replay_prefix(altered, [10]), {})
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'source-A-trace.json'
            for tampered in (False, True):
                if tampered:
                    run['trace'][0]['worker']['candidate_poses'][0]['ego_poses'][0][0] += .5
                path.write_text(json.dumps(run))
                protocol, records = recorded_protocol(pilot_sources(path.parent), [10, 20], 0, 20, .15)
                rows, _, receipts = replay_recorded(protocol, records)
                self.assertEqual(receipts['occluded-exit@+10/seed0/f20'], 'missing_frozen_candidate_receipt')
                if tampered:
                    self.assertFalse(rows)
                    self.assertIn('bank hash', receipts['occluded-exit@+10/seed0/f10'])
                else:
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(trigger_report(protocol, rows)['pair_coverage'], {'matched': 1, 'missing_window': 1})

    def test_planned_source_does_not_disappear_when_no_trace_was_collected(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / 'protocol.json').write_text(json.dumps({'scenes': [{'scene': 'clear-exit', 'exit_shift_ticks': 5}],
                                                                 'modes': ['A'], 'fast_screen': True}))
            protocol, records = recorded_protocol(pilot_sources(directory), [20, 30], 0, 20, .15)
            rows, traces, receipts = replay_recorded(protocol, records)
            self.assertFalse(rows or traces)
            self.assertEqual(len(receipts), 2)
            self.assertEqual(trigger_report(protocol, rows)['pair_coverage'], {'missing_window': 2})

    def test_scripted_cli_exports_compatible_immutable_rows_and_branch_files(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'calibration'
            self.assertEqual(main(['--calibrate', '--output', str(output)]), 0)
            protocol = read_json(output / 'protocol.json')
            rows = list(read_rows(output / 'windows.jsonl'))
            self.assertEqual(trigger_report(protocol, rows), read_json(output / 'trigger-report.json'))
            self.assertIn('scripted_calibration', protocol['evidence'])
            with self.assertRaises(SystemExit):
                main(['--calibrate', '--output', str(output)])

    def test_blind_audit_has_no_fabricated_ratings_or_missing_strata(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'calibration'
            self.assertEqual(main(['--calibrate', '--calibration-audit', '--output', str(output)]), 0)
            status = read_json(output / 'audit-packet-status.json')
            self.assertFalse(status['manual_review_performed'])
            self.assertEqual(status['card_count'], 4)
            self.assertEqual(status['coverage_by_stratum']['false_alarm'], {'planned': 1, 'prepared': 0})
            self.assertEqual(status['coverage_by_stratum']['late_reply'], {'planned': 1, 'prepared': 0})
            with ZipFile(output / 'audit-packet' / 'reviewer-kit.zip') as archive:
                self.assertEqual(sum(name.endswith('.png') for name in archive.namelist()), 12)
                cards = json.loads(archive.read('cards.json'))
                self.assertTrue(all('window_id' not in c for c in cards))
                self.assertEqual(json.loads(archive.read('reviewer-1.json'))['reviewer_id'], '')


if __name__ == '__main__':
    unittest.main()
