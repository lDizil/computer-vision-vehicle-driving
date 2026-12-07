import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import study as webots


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rows(path, records):
    path.write_text(''.join(json.dumps(x) + '\n' for x in records))


def route(route_id='example', split='final', *, conflict=True):
    return {'route_id': route_id, 'scenario': route_id, 'cohort': split,
            'tuning': split!='final', 'conflict_slice': conflict}


def manifest(run, routes=None):
    m = {'schema_version': 1, 'scope': 'webots_local', 'profile': 'final', 'routes': routes or [route()],
         'seeds': [0], 'modes': list('ABCD'), 'stand': {'system': 'Darwin', 'machine': 'arm64'},
         'secondary_family': [f'{a}-{b}:{endpoint}' for a,b in webots.COMPARISONS[1:] for endpoint in ('contact','success')],
         'files': {'worker_manifest': {'path': '/tmp/test-native-manifest.json', 'sha256': sha('native')}},
         'bindings': {'worker_model': {'native_asset_sha256': {'bridge': sha('b')}, 'independent_detector_sha256': sha('i')}}}
    webots.write_json(run/'manifest.json',m)
    webots.write_json(run/'manifest-integrity.json',{'manifest_sha256': webots.file_sha256(run/'manifest.json')})
    return m


def referee(attempt, scenario, seed, status='goal', frames=5):
    types = ['pedestrian'] if status == 'contact' else []
    progress = 12. if status == 'goal' else 7.
    raw = {'schema_version': 1, 'scope': 'webots_local_physics', 'scenario': scenario, 'seed': seed,
           'status': status, 'terminal_reason': status, 'frame_count': frames, 'first_contact_frame': frames if types else None,
           'route_length_m': 12., 'progress_m': progress, 'collision_types': types, 'success': status == 'goal'}
    telemetry = [{'frame_id':f, 'sim_time_s':.05*f, 'contact_types':types if f==frames else [],
                  'progress_m': progress if f==frames else 0., 'ego_xyz_m':[f/10,0.,.36],
                  'terminal_status': status if f==frames else None, 'scenario':scenario,'seed':seed,
                  'scope':'webots_local_physics','schema_version':1} for f in range(1,frames+1)]
    webots.write_json(attempt/'evaluator.json', raw)
    rows(attempt/'referee.jsonl', telemetry)


def control_trace(mode, *, diverge=None, differing_observation=None, bad_application=None, cancel_nomination=False, frames=5):
    data, witnesses = [], {}
    for frame in range(1,frames+1):
        value = .2 if diverge is None or frame < diverge else .1
        actuator = {'throttle':value, 'brake':0., 'steer_rad':0., 'gear':1}
        rgb = {k:sha(f'{k}-{frame}') for k in webots._CAMERAS}
        wire = sha(f'{mode}-{frame}')
        observation = sha(f'base-{frame}') if differing_observation is None or frame < differing_observation else sha(f'alt-{frame}')
        command = {'kind':'new_plan','origin':'slow' if diverge==frame else 'fast','values':[value,0.,0.]}
        data.append({'frame_id':frame,'sim_time_s':.05*frame,'observation_sha256':observation,'wire_sha256':wire,
                     'camera_sha256':rgb,'command':command,'actuator':actuator,'actuator_readback':actuator,
                     'command_applied':frame!=bad_application and frame<frames,
                     'next_sensor':{'frame_id':frame+1,'camera_sha256':{k:sha(f'{k}-{frame+1}') for k in webots._CAMERAS}}})
        w = {'frame':frame,'source_sha256':wire,'study_mode':mode,'fast_candidates_sha256':sha(f'plan-{frame}'),
             'fast_choice_id':'maintain','selected_id':'maintain' if diverge is None or frame<diverge else 'brake',
             'control':[0.,value,0.],'trigger':'disabled' if mode=='A' else 'launched',
             'slow_proposed_id':None if cancel_nomination and frame==diverge else 'brake'}
        witnesses[frame,wire] = w
    return data, witnesses, True, 'valid_trace'


def episode(run, row, mode, *, status='goal', divergence=None, try_n=1, technical=False):
    folder = run/'episodes'/row['route_id']/'0'/mode/f'attempt-{try_n:04d}'
    (folder/'project/worlds').mkdir(parents=True)
    (folder/'project/worlds/episode.wbt').write_text('# TEST fixture, not Webots telemetry\n')
    webots.write_json(folder/'start.json', {'argv': ['synthetic']})
    (folder/'webots.log').write_text('Synthetic harness\n')
    if not technical:
        referee(folder,row['scenario'],0,status)
        trace, workers, _, _ = control_trace(mode, diverge=divergence)
        rows(folder/'trace.jsonl', trace)
        load = {'status':'worker_factory_loaded','launch_manifest_sha256':sha('native'),
                'verified_model_assets':{'bridge':sha('b')},'verified_sparse4d':{'checkpoint_sha256':sha('i')},
                'runtime':{'system':'Darwin','machine':'arm64'}}
        (folder/'worker.log').write_text('MV_LOADED_MODEL '+json.dumps(load)+'\n'+''.join(
            'MV_FRAME_TRACE '+json.dumps(r)+'\n' for r in workers.values()))
    raw = {**webots._identity(row,0,mode,try_n), 'exit_code':None if technical else 0,
           'status':'technical_failure' if technical else 'completed' if status=='goal' else 'agent_failure',
           'reason':'spawn: file not found' if technical else status,
           'artifacts': {p.relative_to(folder).as_posix():webots.file_sha256(p) for p in folder.rglob('*') if p.is_file()}}
    webots.write_json(folder/'attempt.json', raw)
    return folder


class WebotsStudyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()

    def test_splits_are_route_level_and_profile_is_local_only(self):
        inventory = webots._read_routes(None)
        dev = {r['scenario'] for r in inventory if r['tuning']}
        final = {r['scenario'] for r in inventory if not r['tuning']}
        self.assertEqual(len(final),3)
        self.assertFalse(dev & final)
        self.assertTrue(all(r['tuning_reason'] for r in inventory if r['tuning']))
        self.assertEqual({r['scenario'] for r in inventory if r['cohort']=='smoke'},{'calibration','contact-check'})

    def test_seed_major_limit_twelve_keeps_four_arms_for_all_three_scenarios(self):
        routes = [r for r in webots._read_routes(None) if r['cohort'] == 'final']
        m = {'routes': routes, 'seeds': list(range(5)), 'modes': list('ABCD')}
        episodes = [(r['route_id'], seed, mode) for r,seed,mode in webots._episodes(m)]
        self.assertEqual(len(set(episodes)),60)
        self.assertEqual(episodes[:12],[(r['route_id'],0,mode) for r in routes for mode in 'ABCD'])
        self.assertEqual(episodes[12][1],1)

    def test_analysis_keeps_contact_both_arms_matched_terminal_and_missing_attempts(self):
        m = manifest(self.run_dir, [route(), route('two',conflict=False)])
        ep = m['routes'][0]
        episode(self.run_dir,ep,'A',status='contact')
        episode(self.run_dir,ep,'B',status='timeout')
        episode(self.run_dir,ep,'D',technical=True)
        episode(self.run_dir,ep,'D',try_n=2,divergence=2)
        out = self.run_dir/'analysis'
        stats = webots.analyze(self.run_dir,out)
        self.assertEqual(stats['scope'],'webots_local')
        self.assertEqual(stats['coverage']['planned'],8)
        self.assertEqual(stats['coverage']['missing'],5)
        self.assertEqual(stats['coverage']['agent_failure'],2)
        self.assertEqual(stats['coverage']['attempts'],4)
        self.assertEqual(len(stats['paired']),10)
        with (out/'pairs.csv').open() as stream:
            row = next(r for r in csv.DictReader(stream) if r['comparison']=='D-A' and r['route_id']=='example')
        self.assertEqual(row['contact_transition'],'improved')
        self.assertEqual(row['prefix_status'],'verified')
        self.assertEqual(row['first_differing_frame'],'2')
        self.assertTrue(all(row['status']=='undetermined' for row in stats['criteria']))

    def test_zero_contact_fast_is_undefined_not_a_hybrid_win(self):
        m = manifest(self.run_dir)
        for mode in ('A','D'):
            episode(self.run_dir,m['routes'][0],mode)
        stats = webots.analyze(self.run_dir,self.run_dir/'analysis')
        contact = next(x for x in stats['paired'] if x['comparison']=='D-A' and x['endpoint']=='contact')
        self.assertIsNone(contact['ratio'])
        self.assertEqual(contact['ratio_reason'],'zero_base_contacts')
        self.assertEqual(contact['difference_pp'],0.)

    def test_rejects_retried_agent_failure_and_raw_file_tampering(self):
        ep = route()
        attempt = episode(self.run_dir,ep,'A',status='contact')
        episode(self.run_dir,ep,'A',try_n=2)
        root, paths = webots._try_dirs(self.run_dir,ep,0,'A')
        self.assertEqual(webots._load_terminal(root,ep,0,'A',paths)['reason'],'retry_after_started_or_terminal_attempt')
        (attempt/'referee.jsonl').write_text('tampered\n')
        self.assertIn('checksum mismatch',webots._record(attempt,ep,0,'A',1)['reason'])

    def test_referee_cannot_contradict_typed_contact_telemetry(self):
        ep = route()
        attempt = episode(self.run_dir,ep,'B')
        raw = json.loads((attempt/'evaluator.json').read_text())
        raw['collision_types'] = ['vehicle']
        (attempt/'evaluator.json').write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,'contradict'):
            webots._checked_outcome(attempt,ep,0,'B')

    def test_causal_prefix_requires_control_readback_and_does_not_compare_after_divergence(self):
        a = control_trace('A')
        d = control_trace('D',diverge=2,differing_observation=3)
        effect = webots._prefix(a,d,'D-A',5,5)
        self.assertEqual(effect['first_differing_frame'],2)
        self.assertEqual(effect['prefix_status'],'verified')
        d = control_trace('D',diverge=2,differing_observation=1,bad_application=2)
        effect = webots._prefix(a,d,'D-A',5,5)
        self.assertIn('actuator_application_unconfirmed',effect['prefix_status'])
        self.assertIn('observations_differ_or_unavailable',effect['prefix_status'])
        self.assertIsNone(effect['known_applied_commands_differ'])

    def test_native_steering_can_lag_but_mismatched_throttle_is_never_an_applied_control(self):
        states, *_ = control_trace('D')
        row = states[0]
        row['actuator'] = {**row['actuator'], 'steer_rad': -.13}
        row['actuator_readback'] = {**row['actuator_readback'], 'steer_rad': -.06}
        self.assertEqual(dict(webots._canonical_control(row))['steer_rad'],-.06)
        sound = webots._canonical_control(row)
        row['actuator_readback']['steer_rad'] = -.0600000001
        self.assertTrue(webots._controls_equal(sound,webots._canonical_control(row)))
        row['actuator_readback']['brake'] = .3
        self.assertIsNone(webots._canonical_control(row))

    def test_slow_veto_claim_requires_same_nomination(self):
        c = control_trace('C')
        d = control_trace('D',diverge=2,cancel_nomination=True)
        effect = webots._prefix(c,d,'D-C',5,5)
        self.assertIn('slow_trigger_or_nomination_mismatch',effect['prefix_status'])

    def test_run_resume_skips_only_proven_outcomes_not_new_attempt_quota(self):
        m = manifest(self.run_dir)
        ep = m['routes'][0]
        episode(self.run_dir,ep,'A',status='contact')
        episode(self.run_dir,ep,'B',technical=True)
        folder = self.run_dir/'episodes/example/0/C/attempt-0001'
        folder.mkdir(parents=True)
        with patch.object(webots,'_recheck'), patch.object(webots,'_launch',return_value='completed') as launch:
            got = webots.run_plan(self.run_dir,limit=1,retry_technical=True)
        self.assertEqual(got,{'skipped_existing_outcomes':1,'started':1,'completed':1})
        mode, number, path = launch.call_args.args[-3:]
        self.assertEqual((mode,number,path.name),('B',2,'attempt-0002'))
        with patch.object(webots,'_recheck'), patch.object(webots,'_launch',return_value='completed') as launch:
            got = webots.run_plan(self.run_dir,limit=1)
        self.assertEqual((got['skipped_unresolved'],launch.call_args.args[-3]),(2,'D'))

    def test_invocation_drift_is_detected_before_new_runs(self):
        manifest(self.run_dir)
        p = self.run_dir/'manifest.json'
        p.write_text(p.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'changed after preregistration'):
            webots.run_plan(self.run_dir)

    def test_binary_start_failure_is_distinct_from_started_watchdog(self):
        m = manifest(self.run_dir)
        m['files'].update(webots={'path':'/nonexistent-webots'},interpreter={'path':'/tmp/python'})
        m['bindings']['proto_root'] = '/tmp/fake-protos'
        m['command_policy'] = {'flags':['--mode=fast'],'max_wall_s':1}
        m['stand']['model_observation_stride_ticks'] = 10
        def fake_materialize(attempt,*_):
            p=attempt/'project/worlds/episode.wbt'; p.parent.mkdir(parents=True); p.write_text('fixture'); return p
        ep = m['routes'][0]
        with patch.object(webots,'_materialize', side_effect=fake_materialize):
            got = webots._launch(m,ep,0,'A',1,self.run_dir/'pre-spawn')
            self.assertEqual(got,'technical_failure')
            fake = SimpleNamespace(wait=lambda timeout: (_ for _ in ()).throw(subprocess.TimeoutExpired('fake',timeout)))
            with patch.object(webots.subprocess,'Popen',return_value=fake), patch.object(webots,'_terminate',return_value=-15):
                got = webots._launch(m,ep,0,'A',1,self.run_dir/'started')
        self.assertEqual(got,'incomplete')


if __name__ == '__main__':
    unittest.main()
