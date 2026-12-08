import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from recovery import apply_overlay, load_study, STUDY
from test_study import route, manifest, episode


webots = load_study()


class PreControllerNativeCrashTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.route = route()
        self.m = manifest(self.root, [self.route])
        self.m['files']['webots'] = {'path': '/private/tmp/real/Webots.app/Contents/MacOS/webots'}
        self.m['command_policy'] = {'flags':['--mode=fast','--port=38125'], 'max_wall_s':50}
        self.m['stand']['model_observation_stride_ticks'] = 10
        self.rewrite(self.root/'manifest.json', self.m)
        self.digest = webots.file_sha256(self.root/'manifest.json')
        self.rewrite(self.root/'manifest-integrity.json',{'manifest_sha256':self.digest})
        self.attempt = episode(self.root,self.route,'A',technical=True)
        self.world = self.attempt/'project/worlds/episode.wbt'
        self.exe = self.m['files']['webots']['path']
        self.env = {'MV_WEBOTS_ATTEMPT':str(self.attempt),'MV_WEBOTS_REPO':str(webots.REPO),'MV_WEBOTS_PACED':'0',
                    'MV_WEBOTS_MODE':'A','MV_WEBOTS_SCENARIO':'example','MV_WEBOTS_ROUTE_ID':'example','MV_WEBOTS_SEED':'0',
                    'MV_WEBOTS_OBSERVATION_STRIDE':'10','MV_WEBOTS_WORKER_MANIFEST':self.m['files']['worker_manifest']['path'],
                    'HOME':str(self.attempt/'home'),'CFFIXED_USER_HOME':str(self.attempt/'home'),
                    'XDG_CONFIG_HOME':str(self.attempt/'home/.config'),'XDG_CACHE_HOME':str(self.attempt/'home/.cache'),
                    'TMPDIR':str(self.attempt/'home/tmp')}
        self.start = {**webots._identity(self.route,0,'A',1),'command':[self.exe,*self.m['command_policy']['flags'],str(self.world)],
                 'started_utc':'2026-12-07T13:58:58+00:00','controller_env':self.env,
                 'world_sha256':webots.file_sha256(self.world)}
        self.rewrite(self.attempt/'start.json',self.start)
        (self.attempt/'webots.log').write_bytes(b'')
        self.raw = webots.read_json(self.attempt/'attempt.json')
        self.raw.update(status='incomplete',reason='no_terminal_referee_record',exit_code=-11,duration_wall_s=.505,
                        finalized_utc='2026-12-07T13:58:58+00:00')
        self.freeze_attempt(self.attempt,self.raw)
        self.ips = self.root/'webots-test.ips'
        self.native = {'procName':'webots','procPath':'/private/tmp/*/Webots.app/Contents/MacOS/webots','pid':9,
            'procLaunch':'2026-12-07 16:58:58.4457 +0300','captureTime':'2026-12-07 16:58:58.9430 +0300','faultingThread':0,
            'exception':{'signal':'SIGSEGV','type':'EXC_BAD_ACCESS'},
            'threads':[{'frames':[{'symbol':s} for s in webots._STARTUP_STACK]}]}
        self.write_ips()

    @staticmethod
    def rewrite(path,value):
        path.write_text(json.dumps(value))

    def write_ips(self):
        self.ips.write_text(json.dumps({'app_name':'webots'})+'\n'+json.dumps(self.native))
        self.ips_digest = webots.file_sha256(self.ips)

    def freeze_attempt(self,path,raw):
        raw['artifacts'] = {name:webots.file_sha256(path/name) for name in webots._ARTIFACTS if (path/name).is_file()}
        self.rewrite(path/'attempt.json',raw)

    def attest(self, launch=False):
        with patch.object(webots,'_recheck'):
            return webots.attest_startup_crash(self.root,'example',0,'A',self.ips,self.ips_digest,'local-reviewer',launch=launch)

    def status(self):
        root, paths = webots._try_dirs(self.root,self.route,0,'A')
        return webots._load_terminal(root,self.route,0,'A',paths,frozen_sha=self.digest)

    def mock_retry(self,m,r,seed,mode,number,path,*,original_start,startup_verdict_sha):
        second = episode(self.root,r,mode,try_n=number)
        self.assertEqual(second,path)
        chosen = {k:v.replace(str(self.attempt),str(path)) for k,v in original_start['controller_env'].items()}
        command = [*original_start['command'][:-1],str(second/'project/worlds/episode.wbt')]
        self.rewrite(second/'start.json',{**original_start, **webots._identity(r,seed,mode,2), 'command':command,
                     'controller_env':chosen,'startup_verdict_sha256':startup_verdict_sha})
        self.freeze_attempt(second,webots.read_json(second/'attempt.json'))
        return 'completed'

    def test_rejects_an_unpinned_overlay(self):
        with self.assertRaisesRegex(ValueError, 'exact pinned study and patch'):
            apply_overlay(STUDY.read_bytes(), b'mutated patch')

    def test_exact_os_witness_produces_append_only_attested_retry_and_counts_it(self):
        old = (self.attempt/'attempt.json').read_bytes()
        with patch.object(webots,'_launch',side_effect=self.mock_retry):
            response = self.attest(launch=True)
        self.assertEqual(response['retry_status'],'completed')
        self.assertEqual((self.attempt/'attempt.json').read_bytes(),old)
        status = self.status()
        self.assertEqual(status['status'],'completed')
        self.assertEqual(status['attempt_count'],2)
        self.assertEqual(status['attempts'][0]['raw_attempt_status'],'incomplete')
        self.assertEqual(status['attempts'][0]['status'],'technical_failure')
        with self.assertRaisesRegex(ValueError,'cannot replace an outcome'):
            self.attest(launch=True)

    def test_finalized_agent_cannot_be_erased_by_a_valid_startup_stack(self):
        (self.attempt/'referee.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError,'controller or referee'):
            self.attest()

    def test_other_process_timestamp_is_not_admissible(self):
        self.native['captureTime'] = '2026-12-07 17:58:58.9430 +0300'
        self.write_ips()
        with self.assertRaisesRegex(ValueError,'times'):
            self.attest()

    def test_different_qt_crash_is_not_top_line_startup(self):
        self.native['threads'][0]['frames'][1]['symbol'] = 'WbSimulation::run()'
        self.write_ips()
        with self.assertRaisesRegex(ValueError,'does not identify'):
            self.attest()

    def test_rejects_replaced_verdict_and_new_attempt_from_different_world(self):
        with patch.object(webots,'_launch',side_effect=self.mock_retry):
            response = self.attest(launch=True)
        self.assertEqual(self.status()['status'],'completed')
        receipt = self.attempt.parent/'attempt-0002/start.json'
        raw = webots.read_json(receipt); raw['controller_env']['MV_WEBOTS_PACED'] = '1'
        self.rewrite(receipt,raw)
        self.freeze_attempt(receipt.parent,webots.read_json(receipt.parent/'attempt.json'))
        self.assertEqual(self.status()['status'],'invalid')
        self.assertIn('changed model mode',self.status()['reason'])
        self.assertTrue(response['verdict_sha256'])

    def test_after_adjudication_before_retry_no_controller_outcome_counts(self):
        self.attest()
        self.assertEqual(self.status()['status'],'technical_failure')
        self.assertNotIn('contact',self.status())
        (self.attempt.parent/'attempt-0002').mkdir()
        state = self.status()
        self.assertEqual(state['status'],'incomplete')
        self.assertNotIn('success',state)


if __name__ == '__main__':
    unittest.main()
