import hashlib
import json
from pathlib import Path
from struct import pack
import tempfile
import unittest

from carla_wire import CAMERA_NAMES
from study.physics_receipt import _callback_trace, _worker, build_receipt, read_recorder


def put_json(path, value):
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def packet(kind, raw=b''):
    return pack('<BI', kind, len(raw)) + raw


def string(value):
    raw = value.encode('utf-8')
    return pack('<H', len(raw)) + raw


def actor(actor_id, role):
    return (pack('<IB6fI', actor_id, 1, 0., 0., 0., 0., 0., 0., 23)
            + string('vehicle.lincoln.mkz_2020') + pack('<HB', 1, 0)
            + string('role_name') + string(role))


def recording(path, *, count=15, incorrect_control_at=None, duplicate_hero=False, truncate=False,
              clock_start_s=8.5, town='Town13'):
    # Emit the source-defined CARLA 0.9.15 LP64 packet layout, not a simulator capture.
    raw = [pack('<H', 1), string('CARLA_RECORDER'), pack('<q', 1_767_000_000), string(town)]
    for offset in range(count):
        raw += [packet(0, pack('<Qdd', offset+1, -1. if offset == count - 1 else .05, .05*offset)),
                packet(20, pack('<d', clock_start_s + .05 * offset)), packet(7, pack('<H', 0))]
        if offset == 0:
            raw += [packet(2, pack('<H', 2) + actor(17, 'hero') + actor(81, 'hero' if duplicate_hero else 'autopilot'))]
        raw += [packet(6, pack('<HI6fI6f', 2, 81, -999., 0., 0., 0., 0., 0.,
                              17, 10000. + offset, 0., 111., 0., 0., 0.))]
        throttle = 0. if offset < 2 else .2 + offset / 100.
        if offset == incorrect_control_at:
            throttle = .98
        raw += [packet(8, pack('<HI3fBiI3fBi', 2, 81, 0., 0., .87, 0, 1,
                              17, 0., throttle, 0., 0, 1)), packet(1)]
    data = b''.join(raw)
    path.write_bytes(data[:-1] if truncate else data)


def input_trace(folder, mode, *, clock_start_s=8.5, count=15, pause_observation=False, wire_wrong=False,
                black_frame=None):
    rows, worker = [], []
    for i in range(count):
        frame, sim = 300 + i, .05 * (i + 1)
        digest = hashlib.sha256(f'{mode}-{frame}'.encode()).hexdigest()
        camera = dict.fromkeys(CAMERA_NAMES, hashlib.sha256(str(0 if pause_observation else i).encode()).hexdigest())
        if black_frame == i:
            camera[CAMERA_NAMES[0]] = hashlib.sha256(bytes(5_760_000)).hexdigest()
        controls = [0. if i == 0 else .2 + (i + 1) / 100., 0., 0.]
        rows.append({'frame_id': frame, 'sim_time_s': sim, 'carla_elapsed_s': clock_start_s + .05 * i,
                     'camera_sha256': camera, 'sensor_count': 9, 'wire_sha256': digest if i else None,
                     'observation_sha256': digest, 'pose_xyz_rpy_ue': [i * .01, 0., 0., 0., 0., 0.],
                     'motion_ue': [.2, 0., 0., 0.],
                     'command': {'kind': 'new_plan' if i else 'protective', 'id': str(frame), 'values': controls}})
        if i:
            worker.append({'frame': frame, 'sim_us': round(sim * 1_000_000),
                           'source_sha256': ('0'*64 if wire_wrong else digest), 'study_mode': mode,
                           'fast_candidates_sha256': 'c'*64, 'selected_id': 'accelerate'})
    trace = folder / 'trace.jsonl'
    trace.write_text(''.join(f'{json.dumps(row)}\n' for row in rows))
    log = folder / 'worker.log'
    log.write_text(''.join(f'MV_FRAME_TRACE {json.dumps(row)}\n' for row in worker))
    return trace, log


class PhysicsReceiptTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.raw = self.root / 'carla.log'

    def callback(self, **kwargs):
        trace, log = input_trace(self.root, 'A', **kwargs)
        _, ticks = read_recorder(self.raw)
        workers, *_ = _worker(log)
        return _callback_trace(trace, ticks, workers, 'A')

    def test_decodes_absolute_time_hero_positions_and_controls(self):
        recording(self.raw)
        hero, ticks = read_recorder(self.raw)
        self.assertEqual(hero, 17)
        self.assertEqual((ticks[0].local_id, ticks[0].elapsed_s), (1, 8.5))
        self.assertAlmostEqual(ticks[2].xyz_m[0], 100.02)
        self.assertAlmostEqual(ticks[2].control[0], .22, places=6)
        self.assertEqual(ticks[2].control[1:], (0., 0., False))

    def test_rejects_truncation_wrong_map_and_multiple_egos(self):
        for kwargs, error in (({'truncate': True}, 'truncated'), ({'town': 'Town01'}, 'map'),
                              ({'duplicate_hero': True}, 'multiple declarations')):
            with self.subTest(kwargs=kwargs):
                recording(self.raw, **kwargs)
                with self.assertRaisesRegex(ValueError, error):
                    read_recorder(self.raw)

    def test_callback_alignment_witness_uses_exact_next_record_and_next_rgb(self):
        recording(self.raw)
        out = self.callback()
        self.assertTrue(out['frame_binding_verified'])
        self.assertEqual(out['consecutive_full_sensor_packets'], 15)
        self.assertEqual(out['new_plan_controls_recorded_at_next_frame'], 13)
        a = out['feedback_examples'][0]
        self.assertEqual((a['frame_before'], a['frame_after']), (301, 302))
        self.assertEqual((a['recorder_frame_before'], a['recorder_frame_after']), (2, 3))
        self.assertAlmostEqual(a['vehicle_displacement_m'], .01)
        self.assertEqual(a['changed_camera_ids'], list(CAMERA_NAMES))

    def test_no_offset_fitting_and_reject_wrong_server_command(self):
        recording(self.raw, incorrect_control_at=4)
        wrong = self.callback()
        self.assertFalse(wrong['frame_binding_verified'])
        self.assertEqual(wrong['available_controls_not_matched'], 1)
        shifted = self.callback(clock_start_s=8.55)
        self.assertFalse(shifted['frame_binding_verified'])
        self.assertGreater(shifted['callbacks_without_recorder_frame'], 0)

    def test_rejects_constant_next_rgb_wrong_digest_and_black_frames(self):
        recording(self.raw)
        still = self.callback(pause_observation=True)
        self.assertFalse(still['next_observation_feedback_verified'])
        foreign = self.callback(wire_wrong=True)
        self.assertFalse(foreign['frame_binding_verified'])
        self.assertEqual(foreign['bound_worker_frames'], 0)
        black = self.callback(black_frame=8)
        self.assertFalse(black['frame_binding_verified'])
        self.assertEqual(black['consecutive_full_sensor_packets'], 8)

    def test_freeze_receipt_checks_mode_invocation_and_recording_pins(self):
        measured = {'rear_axle_in_actor_ue_m': [-1.4,0.,.3], 'steering_calibration': [2.8,.6,0.,9.],
                    'steering_max_command': .4,
                    'longitudinal_calibration': {'speed_mps': [0.,9.], 'coast_throttle': [0.,.45], 'launch_throttle': .5,
                                                 'max_throttle': .65, 'max_brake': .18, 'speed_gain': .45,
                                                 'deadband_mps': .05}}
        checks = ('stock_optics_verified', 'independent_navigation_verified', 'steering_range_reviewed',
                  'longitudinal_range_reviewed', 'launch_from_rest_verified', 'synchronous_same_frame_wait_verified')
        calibration = put_json(self.root / 'calibration.json', {
            'scope': 'official_guard_review', 'checks': dict.fromkeys(checks, True), **measured})
        sha = lambda part: hashlib.sha256(part.encode()).hexdigest()
        weights = {role: {'sha256': sha(role)} for role in (
            'fast_backbone', 'slow_model', 'fast_head', 'road_head', 'bridge', 'independent_detector')}
        files = {'model_manifest': {'sha256': sha('native')}, 'evaluator_python': {'path': '/synthetic/python'},
                 'evaluator': {'path': '/synthetic/evaluator.py'}, 'agent': {'path': '/synthetic/agent.py'}}
        configs = {}
        for mode in ('A', 'D'):
            configs[mode] = put_json(self.root / f'config-{mode}.json',
                {'pinhole_verified': True, 'planar_verified': True, 'study_mode': mode, **measured})
            folder = self.root / 'episodes' / '3255' / '0' / mode / 'attempt-0001'
            (folder / 'carla-recordings').mkdir(parents=True)
            trace, log = input_trace(folder, mode)
            attestation = {'status': 'worker_factory_loaded', 'launch_manifest_sha256': sha('native'),
                           'runtime': {'system': 'Linux', 'machine': 'x86_64'},
                           'verified_model_assets': {
                               'cache/fast-metric-stage2-v1/trial/heads/fit/vision.safetensors': sha('fast_head'),
                               'cache/fast-ground-road-v1/trial/fit/fits/ground_history.safetensors': sha('road_head'),
                               'cache/paired-slow-v1/fit/results/bridge-projector.safetensors': sha('bridge')},
                           'verified_alignment_backbones': {
                               kind: {'files': {'model.safetensors': {'sha256': sha(role)}}}
                               for kind, role in [('vision','fast_backbone'), ('language','slow_model')]},
                           'verified_sparse4d': {'checkpoint_sha256': sha('independent_detector')}}
            with log.open('a') as stream:
                stream.write('MV_LOADED_MODEL ' + json.dumps(attestation) + '\nMV_STUDY_SEED 0\n')
                stream.write('MV_NATIVE_WORKER ' + json.dumps({'manifest_sha256': sha('native'),
                             'host_profile': 'explicit_linux_candidate'}) + '\n')
            record = folder / 'carla-recordings/RouteScenario_3255_rep0.log'
            recording(record)
            evaluator = put_json(folder/'evaluator.json', {'entry_status': 'Finished', 'sensors': ['carla_camera']*6 +
                ['carla_gnss', 'carla_imu', 'carla_speedometer'], '_checkpoint': {'progress': [1,1], 'records': [{
                    'route_id': 'RouteScenario_3255_rep0', 'town_name': 'Town13', 'index': 0, 'status': 'Perfect',
                    'scores': {'score_composed': 100, 'score_route': 100},
                    'infractions': dict.fromkeys(('collisions_pedestrian','collisions_vehicle','collisions_layout','route_timeout'), [])}]}})
            (folder/'evaluator.log').write_text('Synthetic fixture; no simulator was started\n')
            put_json(folder/'start.json', {'route_id': '3255','seed': 0, 'mode': mode, 'command': [
                '/synthetic/python', '/synthetic/evaluator.py', '--routes-subset', '3255', '--repetitions', '1',
                '--track', 'SENSORS', '--traffic-manager-seed', '0', '--agent', '/synthetic/agent.py', '--routes',
                '/synthetic/leaderboard/data/drivetransformer_bench2drive_dev10.xml',
                '--agent-config', configs[mode]['path'], '--checkpoint', evaluator['path'], '--record', str(record.parent)]})
            artifacts = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (trace, log, record, folder/'evaluator.log', folder/'start.json')}
            put_json(folder/'attempt.json', {'schema_version': 1, 'route_id': '3255', 'seed': 0, 'mode': mode, 'attempt': 1,
                'status': 'completed', 'evaluator_record_status': 'Perfect', 'evaluator_sha256': evaluator['sha256'],
                'artifact_sha256': artifacts})
        manifest = put_json(self.root/'manifest.json', {'scope': 'official_bench2drive', 'profile': 'smoke',
            'track': 'SENSORS', 'carla_version': '0.9.15', 'seeds': [0], 'modes': ['A','D'], 'routes': [
                {'route_id': '3255', 'town': 'Town13'}], 'qualification': {'status': 'official_ready',
                    'host': {'system': 'Linux', 'machine': 'x86_64'}, 'b2d_root': '/synthetic', 'evidence': {
                    'calibration': calibration}, 'files': files, 'weights': weights, 'mode_configs': configs}})
        put_json(self.root/'manifest-integrity.json', {'manifest_sha256': manifest['sha256']})
        receipt = build_receipt(self.root)
        self.assertEqual(receipt['status'], 'verified')  # Exercises input contract, not official CARLA evidence.
        self.assertTrue(receipt['records']['D']['weights_loaded_verified'])
        recording(record, incorrect_control_at=4)
        with self.assertRaisesRegex(ValueError, 'checksum differs'):
            build_receipt(self.root)


if __name__ == '__main__':
    unittest.main()
