"""Exercise launch boundaries without importing any inference dependencies."""

import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import native_worker_factory as factory
import native_worker_launcher as launcher


class WorkerBundleTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name).resolve()
        root = self.work
        self.repo = root / 'repo'
        self.model = root / 'models'
        self.sparse = root / 'sparse'
        self.python_path = root / 'venv' / 'bin' / 'python'
        self.put(self.python_path)
        self.put(self.python_path.parent.parent / 'pyvenv.cfg')
        self.put(self.repo / 'src' / 'hybrid_drive' / '__init__.py')
        self.manifest_path = root / 'profile.json'
        self.manifest = {
            'schema': factory._MANIFEST_SCHEMA,
            'repository': str(self.repo),
            'repository_head': 'synthetic contract fixture',
            'model_base': str(self.model),
            'python': str(self.python_path),
            'python_read_roots': [str(self.python_path.parent.parent)],
            'sparse4d_runtime': str(self.sparse),
            'runtime': {'system': 'Darwin', 'machine': 'arm64', 'python': '3.13.18', 'packages': {'torch': '2.8.0'}},
            'repository_sources': {name: self.put(self.repo / name) for name in (factory.WORKER_PATH, factory.FACTORY_PATH)},
            'model_assets': {name: self.put(self.model / name) for name in factory._MODEL_ASSETS},
            'adapter_sources': {},
            'sparse4d_assets': {'source_commit': '1' * 40, 'checkpoint_size': 3},
        }
        for name in factory._ADAPTERS:
            path = root / 'adapter' / (name + '.py')
            self.manifest['adapter_sources'][name] = {'path': str(path), 'sha256': self.put(path)}
        for name in ('native.py', 'compat.py', 'source.json'):
            self.manifest['sparse4d_assets'][name] = self.put(self.sparse / name)
        self.manifest['sparse4d_assets']['checkpoint_sha256'] = self.put(self.sparse / 'official.pth')
        for name in launcher._SPARSE_OFFICIAL:
            self.put(self.sparse / 'official' / name)
        for name in launcher._SPARSE_DEPS:
            self.put(self.sparse / 'deps' / name)
        alignment = self.model / factory.ALIGNMENT_PATH
        self.put(alignment.parent / 'vision' / 'model.safetensors')
        self.put(alignment.parent / 'language' / 'model.safetensors')
        declaration = {'models': {role: {'directory': role, 'files': {'model.safetensors': {}}}
                                  for role in ('vision', 'language')}}
        self.manifest['model_assets'][factory.ALIGNMENT_PATH] = self.put(alignment, json.dumps(declaration).encode())
        self.write_manifest()

    @staticmethod
    def put(path, data=b'pin'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return sha256(data).hexdigest()

    def write_manifest(self):
        return self.put(self.manifest_path, json.dumps(self.manifest).encode())

    def test_packed_detector_requires_pinned_sources_and_gpu(self):
        self.manifest.update(packed_detector=True, reuse_adjacent_features=True)
        for options in ({}, {'accelerated': True}, {'mac_fast_component_mps': True}):
            self.manifest.update(options)
            self.write_manifest()
            with self.assertRaises(ValueError):
                factory.read_manifest(self.manifest_path)
        for name in factory.ACCELERATION_SOURCES:
            self.manifest['repository_sources'][name] = self.put(self.repo / name)
        self.write_manifest()
        factory.read_manifest(self.manifest_path)

    def test_inventory_means_layout_only_and_does_not_execute_a_model(self):
        out = io.StringIO()
        with patch.object(launcher.platform, 'system', return_value='Darwin'), \
                patch.object(launcher.platform, 'machine', return_value='arm64'), \
                patch.object(launcher.os, 'execve') as execve, redirect_stdout(out):
            launcher.main(['--inventory', '--manifest', str(self.manifest_path)])
        receipt = json.loads(out.getvalue())
        self.assertEqual(receipt['backend_eligibility'], 'eligible_platform')
        self.assertEqual(receipt['manifest_sha256'], sha256(self.manifest_path.read_bytes()).hexdigest())
        self.assertEqual(receipt['adapter_sources_verified'], sorted(factory._ADAPTERS))
        self.assertFalse(receipt['model_loaded'])
        self.assertFalse(receipt['inference_run'])
        self.assertFalse(list(self.work.glob('mv-native-worker-*')))
        execve.assert_not_called()

    def test_no_worker_or_unsandboxed_fallback_on_unqualified_host(self):
        args = argparse.Namespace(manifest=[self.manifest_path], inventory=False)
        with patch.object(launcher.platform, 'system', return_value='Linux'), \
                patch.object(launcher.platform, 'machine', return_value='x86_64'), \
                patch.object(launcher, '_read_scope') as read_scope:
            with self.assertRaisesRegex(RuntimeError, 'Linux launch is not qualified'):
                launcher.run(args, [])
        read_scope.assert_not_called()

    def test_same_manifest_bytes_bound_to_worker_and_duplicate_keys_refused(self):
        _, expected = factory.read_manifest(self.manifest_path)
        self.manifest['reuse_adjacent_features'] = True
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'changed between launcher and worker'):
            factory.read_manifest(self.manifest_path, expected)
        original = self.manifest_path.read_bytes()
        self.manifest_path.write_bytes(original[:-1] + b', "reuse_adjacent_features": false}')
        with self.assertRaisesRegex(ValueError, 'Duplicate field'):
            factory.read_manifest(self.manifest_path)

    def test_cuda_opt_in_requires_linux_and_exact_cuda_wheels(self):
        self.manifest["linux_cuda_dino"] = True
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "isolated Linux amd64 cu126"):
            factory.read_manifest(self.manifest_path)

        runtime = self.manifest["runtime"]
        runtime.update(system="Linux", machine="x86_64", packages={
            "torch": "2.8.0+cu126", "torchvision": "0.23.0+cu126",
        })
        self.manifest["linux_candidate"] = True
        self.write_manifest()
        manifest, _ = factory.read_manifest(self.manifest_path)
        self.assertIs(manifest["linux_cuda_dino"], True)

        for conflicting in ({"linux_candidate": False}, {"mac_fast_component_mps": True},
                            {"runtime": {**runtime, "packages": {"torch": "2.8.0+cpu"}}}):
            with self.subTest(conflicting=conflicting):
                self.put(self.manifest_path, json.dumps({**self.manifest, **conflicting}).encode())
                with self.assertRaisesRegex(ValueError, "isolated Linux amd64 cu126"):
                    factory.read_manifest(self.manifest_path)

    def test_pace_target_is_bounded_and_only_loaded_from_the_pinned_profile(self):
        self.manifest['fast_pace_target_mps'] = 5.
        self.write_manifest()
        with self.assertRaisesRegex(ValueError,'source pinned'):
            factory.read_manifest(self.manifest_path)
        self.manifest['repository_sources'][factory.PACE_PATH]=self.put(self.repo/factory.PACE_PATH)
        for value in (True, '5', 8.001, .3, None):
            self.manifest['fast_pace_target_mps']=value
            self.write_manifest()
            with self.assertRaisesRegex(ValueError,'bounded'):
                factory.read_manifest(self.manifest_path)
        self.manifest['fast_pace_target_mps']=5.
        self.write_manifest()
        manifest,_=factory.read_manifest(self.manifest_path)
        self.assertEqual(manifest['fast_pace_target_mps'],5.)
        factory.verify_repository_sources(manifest)

    def test_pins_cannot_escape_repository_or_hide_modified_source(self):
        self.manifest['repository_sources']['src/hybrid_drive/../../secret'] = '0' * 64
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'below their declared roots'):
            factory.read_manifest(self.manifest_path)
        del self.manifest['repository_sources']['src/hybrid_drive/../../secret']
        self.write_manifest()
        self.put(self.repo / factory.WORKER_PATH, b'new bytes')
        manifest, _ = factory.read_manifest(self.manifest_path)
        with self.assertRaisesRegex(ValueError, 'Pinned source changed'):
            factory.verify_repository_sources(manifest)

    def test_scope_is_current_artifacts_not_model_base_or_dataset(self):
        scope, artifacts = launcher._read_scope(self.manifest, self.manifest_path, self.repo)
        self.assertNotIn(self.model, scope)
        self.assertNotIn(self.sparse / 'official', scope)
        self.assertNotIn(self.sparse / 'deps', scope)
        self.assertIn(self.model / 'assets/alignment-backbones-v1/vision/model.safetensors', artifacts)
        dataset = self.work / 'dataset'
        dataset.mkdir()
        self.manifest['python_read_roots'].append(str(dataset))
        with self.assertRaisesRegex(ValueError, 'system roots containing the interpreter'):
            launcher._read_scope(self.manifest, self.manifest_path, self.repo)

    def test_dedicated_environment_does_not_forward_ambient_variables(self):
        with patch.dict(os.environ, {'HF_TOKEN': 'fake', 'HTTP_PROXY': 'fake', 'PYTHONPATH': 'fake', 'HOME': 'fake'}):
            env = launcher._clean_environment(self.repo, self.manifest_path, '0' * 64, self.work / 'new-run')
        self.assertNotIn('HF_TOKEN', env)
        self.assertNotIn('HTTP_PROXY', env)
        self.assertEqual(env['HOME'], str(self.work / 'new-run/home'))
        self.assertNotIn('fake', env['PYTHONPATH'])
        self.assertEqual(env[factory.MANIFEST_ENV], str(self.manifest_path))

    def test_rejects_factory_override_abbreviation_and_repeated_launcher_flags(self):
        base = ['--worker', '--manifest', str(self.manifest_path)]
        for extra in (['--factory', 'other:call'], ['--f=other:call'], ['--manifest', str(self.manifest_path)],
                      ['--session', 'one', '--session=two']):
            with self.subTest(extra=extra), patch.object(launcher, 'run') as run, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    launcher.main(base + extra)
                self.assertEqual(caught.exception.code, 2)
                run.assert_not_called()

    def test_launcher_and_stdlib_factory_surface_accept_evaluator_grammar(self):
        for module in (launcher, factory):
            ast.parse(Path(module.__file__).read_text(), feature_version=(3, 7))


if __name__ == '__main__':
    unittest.main()


class LinuxCandidateTest(unittest.TestCase):
    def test_explicit_cpu_candidate_still_checks_host_and_manifest(self):
        linux = {'system':'Linux','machine':'x86_64'}
        self.assertEqual(launcher._host_status('Linux','x86_64',linux), 'unqualified_host')
        self.assertEqual(launcher._host_status('Linux','x86_64',linux,linux=True), 'explicit_linux_candidate')
        self.assertEqual(launcher._host_status('Linux','arm64',linux,linux=True), 'unqualified_host')
        self.assertEqual(launcher._host_status('Linux','amd64',linux,linux=True), 'manifest_host_mismatch')

    def test_cuda_diagnostics_are_a_distinct_linux_profile(self):
        runtime = {"system": "Linux", "machine": "x86_64"}
        self.assertEqual(launcher._host_status("Linux", "x86_64", runtime, linux=True, cuda_dino=True),
                         "explicit_linux_cuda_dino_diagnostic")
        self.assertEqual(launcher._host_status("Linux", "x86_64", runtime, cuda_dino=True),
                         "unqualified_host")

    def test_cuda_profile_requires_exactly_one_device_and_disables_tf32(self):
        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                               get_device_name=lambda ordinal: "fixture GPU",
                               get_device_capability=lambda ordinal: (8, 9))
        matmul = SimpleNamespace(allow_tf32=True)
        cudnn = SimpleNamespace(allow_tf32=True)
        fake_torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.6"),
                                     backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn))
        profile = factory._setup_cuda_dino(fake_torch)
        self.assertEqual(profile["feature_return_device"], "cpu")
        self.assertIs(matmul.allow_tf32, False)
        self.assertIs(cudnn.allow_tf32, False)
        cuda.device_count = lambda: 2
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            factory._setup_cuda_dino(fake_torch)

    def test_cuda_scope_is_fixed_and_never_admits_a_regular_file_or_symlink(self):
        with patch.object(launcher.Path, "lstat", return_value=SimpleNamespace(st_mode=0o020600)):
            nodes = launcher._cuda_device_nodes()
        with patch.object(launcher.Path, "lstat", return_value=SimpleNamespace(st_mode=0o120777)):
            with self.assertRaisesRegex(RuntimeError, "without symlink"):
                launcher._cuda_device_nodes()
        with TemporaryDirectory() as work:
            scratch = Path(work)
            command = launcher._linux_command((), (), scratch, Path(sys.executable), ["worker.py"], cuda_nodes=nodes)
            devices = [tuple(command[n+1:n+3]) for n, flag in enumerate(command) if flag == "--dev-bind"]
            self.assertEqual(devices, [("/dev/nvidia0", "/dev/nvidia0"), ("/dev/nvidiactl", "/dev/nvidiactl"),
                                       ("/dev/nvidia-uvm", "/dev/nvidia-uvm")])
            self.assertIn("--unshare-all", command)
            with self.assertRaisesRegex(ValueError, "Unexpected device scope"):
                launcher._linux_command((), (), scratch, Path(sys.executable), [], cuda_nodes=("/dev",))

    def test_linux_worker_builds_readonly_mounts_no_host_network_or_evaluator_data(self):
        with TemporaryDirectory() as work:
            base = Path(work)
            python = Path(sys.executable)
            scratch = base/'scratch'; scratch.mkdir()
            source = base/'source'; source.mkdir()
            weights = base/'weights'; weights.touch()
            params = launcher._linux_command((source,),(weights,),scratch,python,['worker.py'])
            self.assertIn('--unshare-all',params)
            self.assertIn('--die-with-parent',params)
            self.assertNotIn('--dev-bind',params)
            self.assertEqual(params[params.index(str(weights))-1], '--ro-bind')
            self.assertEqual(params.count('--bind'),1)
            self.assertEqual(params[params.index('--bind')+1],str(scratch))
            self.assertNotIn(str(Path.home()),params)
