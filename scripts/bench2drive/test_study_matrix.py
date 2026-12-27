"""Exercise the matrix with a fake evaluator; no CARLA, models, or hardware."""

import fcntl
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from study import matrix
from study.route_attempts import Route, load_episode


FAKE_EVALUATOR = '''
import argparse, json, os, sys
from pathlib import Path

parser = argparse.ArgumentParser()
for name in ('host', 'port', 'traffic-manager-port', 'traffic-manager-seed', 'gpu-rank', 'routes',
             'routes-subset', 'repetitions', 'track', 'agent', 'agent-config', 'checkpoint', 'debug-checkpoint'):
    parser.add_argument('--' + name, required=True)
args = parser.parse_args()
assert args.track == 'SENSORS' and args.repetitions == '1' and args.host == '127.0.0.1'
assert args.traffic_manager_seed == os.environ['PYTHONHASHSEED'] == os.environ['MV_STUDY_EPISODE_SEED']
mode = json.loads(Path(args.agent_config).read_text())['study_mode']
checkpoint = Path(args.checkpoint)
assert 'attempt-' in checkpoint.parent.name
assert str(checkpoint.parent / 'trace.jsonl') == os.environ['MV_STUDY_TRACE']
Path(os.environ['MV_STUDY_TRACE']).write_text(json.dumps({'fixture': True, 'mode': mode, 'tm_seed': int(args.traffic_manager_seed)}) + '\\n')
if os.environ.get('FIXTURE_READY'):
    import time
    Path(os.environ['FIXTURE_READY']).touch()
    until = time.monotonic() + 10
    release = Path(os.environ['FIXTURE_RELEASE'])
    while not release.exists() and time.monotonic() < until:
        time.sleep(.02)
if mode == 'C' and checkpoint.parent.name == 'attempt-0001':
    print('synthetic preemption; not an agent outcome')
    sys.exit(12)
infractions = {kind: [] for kind in ('collisions_layout', 'collisions_vehicle', 'collisions_pedestrian', 'route_timeout')}
if mode == 'B':
    infractions['collisions_vehicle'].append('fixture contact')
if mode == 'D':
    infractions['route_timeout'].append('fixture timeout')
record = {'index': 0, 'route_id': f'RouteScenario_{args.routes_subset}_rep0', 'town_name': 'Town13',
          'status': 'Failed - Agent crashed' if mode == 'B' else ('Failed' if mode == 'D' else 'Perfect'),
          'scores': {'score_composed': 2 if mode in 'BD' else 100, 'score_route': 10 if mode in 'BD' else 100},
          'infractions': infractions}
checkpoint.write_text(json.dumps({'entry_status': 'Started' if mode == 'B' else 'Finished',
                                 '_checkpoint': {'progress': [1, 1], 'records': [record]}}))
if mode == 'B':
    sys.exit(1)
'''


class MatrixTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.episode = self.root / "episodes/3255/4"
        self.manifest = {"scope": "synthetic_fixture", "profile": "dev10", "modes": list("ABCD"), "seeds": [4],
                         "routes": [{"route_id": "3255", "town": "Town13"}]}
        matrix._write_once(self.root / "manifest.json", self.manifest)
        b2d = self.root / "upstream"
        evaluator = b2d / matrix.EVALUATOR
        evaluator.parent.mkdir(parents=True)
        evaluator.write_text(FAKE_EVALUATOR)
        configs = {}
        for mode in "ABCD":
            path = self.root / f"{mode}.json"
            matrix._write_once(path, {"study_mode": mode})
            configs[mode] = {"path": str(path)}
        self.config = {"b2d_root": str(b2d), "files": {"agent": {"path": str(matrix.AGENT)},
                        "evaluator_python": {"path": sys.executable}}, "rpc_port": 2000, "traffic_manager_port": 8000,
                        "gpu_rank": 0, "record_carla": False, "mode_configs": configs, "evaluator_env": {}}

    def test_terminal_failure_is_preserved_and_resume_keeps_exact_seed(self):
        summary = matrix._run_plan(self.root, self.manifest, self.config, limit=2)
        self.assertEqual(summary["attempts_started"], 2)
        a = self.episode / "A/attempt-0001"
        b = self.episode / "B/attempt-0001"
        self.assertEqual(matrix._json(a / "attempt.json")["status"], "completed")
        self.assertEqual(matrix._json(b / "attempt.json")["status"], "agent_failure")
        self.assertEqual(matrix._json(b / "attempt.json")["exit_code"], 1)
        self.assertEqual(matrix._json(b / "trace.jsonl")["tm_seed"], 4)
        self.assertEqual(matrix._json(b / "attempt.json")["evaluator_sha256"], matrix.sha256(b / "evaluator.json"))
        b_raw = (b / "evaluator.json").read_bytes()
        resumed = matrix._run_plan(self.root, self.manifest, self.config, retry_technical=True)
        self.assertEqual(resumed, {"attempts_started": 1, "last_status": "incomplete", "skipped_terminal": 2,
                                   "skipped_unresolved": 0})
        self.assertFalse((self.episode / "B/attempt-0002").exists())
        self.assertEqual((b / "evaluator.json").read_bytes(), b_raw)

    def test_requires_manual_infrastructure_evidence_before_retry(self):
        matrix._run_plan(self.root, self.manifest, self.config)
        first = self.episode / "C/attempt-0001"
        digests = {name: matrix.sha256(first / name) for name in ("start.json", "attempt.json", "evaluator.log")}
        summary = matrix._run_plan(self.root, self.manifest, self.config, retry_technical=True)
        self.assertEqual(summary["skipped_unresolved"], 1)
        self.assertFalse((self.episode / "C/attempt-0002").exists())
        d = self.episode / "D/attempt-0001"
        self.assertEqual(matrix._json(d / "attempt.json")["status"], "agent_failure")
        evidence = self.root / "infra.txt"
        evidence.write_text("Fixture only: independent scheduler reported node interruption prior to route.")
        with self.assertRaisesRegex(ValueError, "only the same incomplete attempt"):
            matrix.review_technical(self.root, "3255", 4, "D", 1, "scheduler_preemption", "fixture", "reviewer", evidence)
        matrix.review_technical(self.root, "3255", 4, "C", 1, "scheduler_preemption", "fixture", "reviewer", evidence)
        verdict = matrix.verify_technical_verdict(first, "3255", 4, "C", 1)
        self.assertEqual(verdict["evidence"]["sha256"], matrix.sha256(evidence))
        continued = matrix._run_plan(self.root, self.manifest, self.config, retry_technical=True)
        self.assertEqual(continued["attempts_started"], 1)
        self.assertEqual(matrix._json(self.episode / "C/attempt-0002/attempt.json")["status"], "completed")
        self.assertEqual({name: matrix.sha256(first / name) for name in digests}, digests)
        (first / "technical-evidence").write_text("altered")
        with self.assertRaisesRegex(ValueError, "evidence missing or changed"):
            matrix.verify_technical_verdict(first, "3255", 4, "C", 1)

    def test_partial_checkpoint_contact_is_not_reviewable(self):
        matrix._run_plan(self.root, self.manifest, self.config)
        one = self.episode / "C/attempt-0001"
        row = {"route_id": "RouteScenario_3255_rep0", "infractions": {"collisions_layout": ["fixture contact"]}}
        matrix._write_once(one / "evaluator.json", {"_checkpoint": {"records": [row], "progress": [0, 1]}})
        evidence = self.root / "infra.txt"
        evidence.write_text("Fixture only: renderer failure.")
        with self.assertRaisesRegex(ValueError, "partial checkpoint already records an agent outcome"):
            matrix.review_technical(self.root, "3255", 4, "C", 1, "driver_reset", "fixture", "reviewer", evidence)

    def test_agent_deadline_log_blocks_retry_even_without_checkpoint(self):
        matrix._run_plan(self.root, self.manifest, self.config)
        one = self.episode / "C/attempt-0001"
        (one / "evaluator.log").write_text("RuntimeError: Agent took longer than 600.0s to send its command\033[0m\n")
        evidence = self.root / "infra.txt"
        evidence.write_text("Fixture only: suspect but unqualified driver reset.")
        with self.assertRaisesRegex(ValueError, "agent command deadline"):
            matrix.review_technical(self.root, "3255", 4, "C", 1, "driver_reset", "fixture", "reviewer", evidence)

    def test_terminal_checkpoint_drift_is_unresolved_and_not_retried(self):
        matrix._run_plan(self.root, self.manifest, self.config, limit=1)
        original = self.episode / "A/attempt-0001/evaluator.json"
        original.write_bytes(original.read_bytes() + b"\n")
        summary = matrix._run_plan(self.root, self.manifest, self.config, limit=1, retry_technical=True)
        self.assertEqual(summary["skipped_unresolved"], 1)
        self.assertFalse((self.episode / "A/attempt-0002").exists())
        self.assertTrue((self.episode / "B/attempt-0001").exists())

    def test_failed_spawn_can_be_retried_without_erasing_the_first_attempt(self):
        with patch.object(matrix.subprocess, "run", side_effect=FileNotFoundError("fixture: cannot spawn process")):
            matrix._run_plan(self.root, self.manifest, self.config)
        first = self.episode / "A/attempt-0001/attempt.json"
        finding = matrix._json(first)
        self.assertEqual((finding["status"], finding["failure_stage"]), ("technical_failure", "spawn"))
        self.assertIsNone(finding["exit_code"])
        matrix._run_plan(self.root, self.manifest, self.config, limit=1, retry_technical=True)
        self.assertEqual(matrix._json(self.episode / "A/attempt-0002/attempt.json")["status"], "completed")
        self.assertEqual(matrix._json(first), finding)

    def test_recover_terminal_contact_does_not_restart_or_claim_verified_trace(self):
        matrix._run_plan(self.root, self.manifest, self.config, limit=2)
        target = self.episode / "B/attempt-0001"
        sealed = target / "attempt.json"
        sealed.unlink()
        self._use_frozen_recovery_manifest()
        saved = (target / "evaluator.json").read_bytes()
        with patch.object(matrix.subprocess, "run") as process:
            result = matrix.recover_terminal(self.root, "3255", 4, "B", 1)
        process.assert_not_called()
        self.assertEqual(result["status"], "agent_failure")
        metadata = matrix._json(sealed)
        self.assertIsNone(metadata["exit_code"])
        self.assertEqual(metadata["evaluator_sha256"], matrix.sha256(target / "evaluator.json"))
        self.assertIn("recovered_utc", metadata)
        self.assertNotIn("finished_utc", metadata)
        self.assertEqual((target / "evaluator.json").read_bytes(), saved)
        route = Route("3255", "Town13", ("ParkingCrossingPedestrian",), True, False)
        record = load_episode(self.root, route, 4, "B")
        self.assertTrue(record.outcome.contacted)
        self.assertEqual(record.representative.trace_integrity, "recovered_without_process_exit")
        with self.assertRaisesRegex(ValueError, "cannot replace"):
            matrix.recover_terminal(self.root, "3255", 4, "B", 1)
        resumed = matrix._run_plan(self.root, self.manifest, self.config, limit=1, retry_technical=True)
        self.assertEqual(resumed["skipped_terminal"], 2)
        self.assertFalse((self.episode / "B/attempt-0002").exists())

    def test_recovery_refuses_incomplete_or_wrong_seed_invocation(self):
        matrix._run_plan(self.root, self.manifest, self.config)
        target = self.episode / "C/attempt-0001"
        (target / "attempt.json").unlink()
        exemplar = self.episode / "A/attempt-0001/evaluator.json"
        outcome = matrix._json(exemplar)
        outcome["_checkpoint"]["progress"] = [0, 1]
        (target / "evaluator.json").write_text(json.dumps(outcome))
        self._use_frozen_recovery_manifest()
        with self.assertRaisesRegex(ValueError, "terminal evaluator record"):
            matrix.recover_terminal(self.root, "3255", 4, "C", 1)
        (target / "evaluator.json").write_bytes(exemplar.read_bytes())
        start = matrix._json(target / "start.json")
        start["command"][start["command"].index("--traffic-manager-seed") + 1] = "3"
        (target / "start.json").write_text(json.dumps(start))
        with self.assertRaisesRegex(ValueError, "invocation"):
            matrix.recover_terminal(self.root, "3255", 4, "C", 1)
        self.assertFalse((target / "attempt.json").exists())

    def _use_frozen_recovery_manifest(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps({**self.manifest, "scope": "official_bench2drive",
                                    "qualification": {**self.config, "status": "official_ready"}}))
        matrix._write_once(path.with_name("manifest-integrity.json"), {"manifest_sha256": matrix.sha256(path)})

    def test_evaluator_keeps_run_and_installation_locks_after_runner_exit(self):
        launcher = self.root / "CarlaUE4.sh"
        launcher.touch()
        ready = self.root / "ready"
        release = self.root / "release"
        self.config["evaluator_env"].update(FIXTURE_READY=str(ready), FIXTURE_RELEASE=str(release))
        config_file = self.root / "fixture-config.json"
        matrix._write_once(config_file, self.config)
        runner = self.root / "runner.py"
        runner.write_text(
            "import fcntl, sys\n"
            "from pathlib import Path\n"
            "from study.matrix import _json, _lock, _run_plan\n"
            "root = Path(sys.argv[1])\n"
            "with _lock(root) as run_lock, (root / 'CarlaUE4.sh').open('rb') as carla_lock:\n"
            "    fcntl.flock(carla_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "    _run_plan(root, _json(root / 'manifest.json'), _json(root / 'fixture-config.json'),\n"
            "              limit=1, lock_fds=(run_lock.fileno(), carla_lock.fileno()))\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(matrix.__file__).resolve().parents[1])}
        proc = subprocess.Popen([sys.executable, runner, self.root], env=env)
        try:
            cutoff = time.monotonic() + 5
            while not ready.is_file() and proc.poll() is None and time.monotonic() < cutoff:
                time.sleep(.02)
            self.assertTrue(ready.is_file())
            proc.kill()
            self.assertNotEqual(proc.wait(timeout=5), 0)
            with self.assertRaises(BlockingIOError), matrix._lock(self.root):
                self.fail("runner lock was released while evaluator was alive")
            with launcher.open("rb") as second, self.assertRaises(BlockingIOError):
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            release.touch()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        cutoff = time.monotonic() + 5
        while True:
            try:
                with matrix._lock(self.root), launcher.open("rb") as second:
                    fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= cutoff:
                    self.fail("locks remained held after evaluator finished")
                time.sleep(.02)

    def test_lock_and_write_once(self):
        with matrix._lock(self.root):
            with self.assertRaises(BlockingIOError), matrix._lock(self.root):
                self.fail("second executor acquired an already held lock")
        with self.assertRaises(FileExistsError):
            matrix._write_once(self.root / "manifest.json", {"oops": True})
        self.assertEqual(matrix._json(self.root / "manifest.json"), self.manifest)

    def test_smoke_receipt_checks_both_arms_packet_count_and_raw_evaluator_files(self):
        smoke = {**self.manifest, "profile": "smoke", "modes": ["A", "D"], "seeds": [0]}
        matrix._run_plan(self.root, smoke, self.config)

        def reference(path):
            return {"path": str(path), "sha256": matrix.sha256(path)}

        records = {}
        cal=self.root/'calibration.json'
        cal.write_text('{}')
        calibration=reference(cal)
        pin='d'*64
        for mode in smoke["modes"]:
            attempt = self.root / "episodes" / "3255" / "0" / mode / "attempt-0001"
            recorder, worker = attempt / 'physics.log', attempt / 'worker.log'
            recorder.write_text('fixture recorder')
            worker.write_text('fixture attestation')
            records[mode] = {
                "evaluator": reference(attempt / "evaluator.json"), "trace": reference(attempt / "trace.jsonl"),
                "recorder":reference(recorder), "worker_log":reference(worker), "invocation":reference(attempt/'start.json'),
                "calibration_sha256":calibration['sha256'],
                "consecutive_full_sensor_packets": 12, "frame_binding_verified": True, "calibration_verified": True,
                "weights_loaded_verified": True, "vehicle_state_feedback_verified": True,
                "next_observation_feedback_verified": True,
            }
        data = {"route_id":"3255","town":"Town13","track":"SENSORS","seed":0,"records":records,
                "schema_version":1,"scope":"official_recorder_post_run","status":"verified",
                "calibration":calibration,"model_manifest_sha256":pin,"manifest":reference(self.root/'manifest.json')}
        receipt = self.root / "receipt.json"
        matrix._write_once(receipt, data)
        kwargs=dict(calibration=calibration,model_manifest_sha256=pin)
        self.assertEqual(len(matrix._validate_smoke_receipt(receipt,**kwargs)),10)
        with self.assertRaisesRegex(ValueError,'exact current calibration and model'):
            matrix._validate_smoke_receipt(receipt,calibration=calibration,model_manifest_sha256='0'*64)
        records["D"]["consecutive_full_sensor_packets"] = 11
        receipt.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "12-frame feedback evidence for smoke mode D"):
            matrix._validate_smoke_receipt(receipt,**kwargs)

    def test_executable_path_preserves_virtual_environment_symlink(self):
        link = self.root / "venv-python"
        link.symlink_to(sys.executable)
        self.assertEqual(matrix._absolute(link, "executable"), link)


class EvaluatorEnvironmentTest(unittest.TestCase):
    def test_scenario_discovery_uses_the_pinned_root_not_the_ambient_environment(self):
        b2d = Path("/locked/bench2drive")
        carla = Path("/locked/carla")
        egg = carla / "client.egg"
        with patch.dict(os.environ, {"SCENARIO_RUNNER_ROOT": "/other/scenarios"}):
            env = matrix._evaluator_environment(carla, egg, b2d, {})
        self.assertEqual(Path(env["SCENARIO_RUNNER_ROOT"]), b2d / "scenario_runner")
        self.assertIn(env["SCENARIO_RUNNER_ROOT"], env["PYTHONPATH"].split(os.pathsep))
        with self.assertRaisesRegex(ValueError, "unexpected evaluator environment option"):
            matrix._evaluator_environment(carla, egg, b2d, {"SCENARIO_RUNNER_ROOT": "/other/scenarios"})


class ActuatorProfileTest(unittest.TestCase):
    def test_study_wait_must_fit_both_budgets_before_launch(self):
        config = dict(same_frame_wait_s=24., frame_budget_s=30., slow_budget_s=26., synchronous_wait_verified=True)
        matrix._validate_study_wait(config)
        for override in (dict(frame_budget_s=20.), dict(slow_budget_s=20.), dict(same_frame_wait_s=25.),
                         dict(same_frame_wait_s=0.), dict(same_frame_wait_s=True), dict(synchronous_wait_verified=False)):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, 'bounded same-frame wait'):
                matrix._validate_study_wait(dict(config, **override))

    def test_refuses_diagnostic_or_substituted_calibration(self):
        config = {"steering_calibration": [2.8,.5,0.,5.], "steering_max_command": .45,
                  "rear_axle_in_actor_ue_m": [-1.4,0.,.3], "longitudinal_calibration": {"fixture": True}}
        keys = ("stock_optics_verified", "independent_navigation_verified", "steering_range_reviewed",
                "longitudinal_range_reviewed", "launch_from_rest_verified", "synchronous_same_frame_wait_verified")
        reviewed = {**config, "scope": "official_guard_review", "checks": dict.fromkeys(keys, True)}
        matrix._validate_calibration_binding(config, reviewed)
        for evidence in (dict(reviewed, scope="diagnostic_only"), dict(reviewed, steering_max_command=.6),
                         dict(reviewed, checks={})):
            with self.assertRaisesRegex(ValueError, "must match"):
                matrix._validate_calibration_binding(config, evidence)

    def test_declared_checks_do_not_substitute_for_measured_files(self):
        review = {"schema": "mv-smoke-reviewed-calibration-v1", "route_id": "3255", "town": "Town13",
                  "reviewer": "fixture reviewer"}
        with self.assertRaisesRegex(ValueError, "requires optical, navigation and closed-loop"):
            matrix._validate_calibration_measurements(review)

    def test_closed_loop_rejects_repeated_or_missed_cases_even_if_declared_passed(self):
        thresholds = {"maximum_scored_phase_fallback_rate": .02}
        protocol = {"sim_dt_s": .05, "repeats": 2, "thresholds": thresholds,
                    "cases": [{"name": name, "schedule": [{"name": "stop", "ticks": 60}]}
                              for name in ("speed_ladder", "no_twitch_ramp", "left_1.5mps", "right_1.5mps",
                                           "left_3.4mps", "right_3.4mps")]}
        fields = ("rear_axle_in_actor_ue_m", "steering_calibration", "steering_max_command", "longitudinal_calibration")
        declared = dict.fromkeys(fields)
        checks = dict.fromkeys(("speed_mae", "fallback_rate", "stop_s", "sensor_speed", "curvature"), True)
        matrix_path = Path(matrix.__file__).resolve().parents[1]
        sources = {name: matrix.sha256(matrix_path/f"{name}.py") for name in ("carla_adapter", "carla_steering", "carla_navfix")}
        case = {"case": "speed_ladder", "repeat": 0, "passed": True, "collisions": [],
                "scores": [{"stage": "stop", "frames": 60, "checks": checks}]}
        summary = {"configuration": declared, "filter_ax": True, "passed": True, "failure": None,
                   "controller": {"code_sha256": sources}, "cases": [case]*12}
        with self.assertRaisesRegex(ValueError, "missing or failed"):
            matrix._validate_closed_loop_calibration(summary, protocol, declared)

    def test_model_worker_must_use_the_same_committed_tree(self):
        from study.native_profile import PINNED_RUNTIME
        from native_worker_factory import FACTORY_PATH, PACE_PATH, WORKER_PATH

        pins = {name: matrix.sha256(matrix.ROOT/name) for name in (WORKER_PATH, FACTORY_PATH, PACE_PATH, *PINNED_RUNTIME)}
        revision = 'a'*40
        profile = {"repository": str(matrix.ROOT), "repository_head": revision, "repository_sources": pins}
        matrix._validate_model_checkout(profile, revision)
        for candidate in (dict(profile, repository="/older/checkout"), dict(profile, repository_head='b'*40),
                          dict(profile, repository_sources={**pins, WORKER_PATH: 'c'*64})):
            with self.assertRaisesRegex(ValueError, "current study checkout"):
                matrix._validate_model_checkout(candidate, revision)

    def test_requires_matching_measured_speed_envelopes(self):
        config = {"steering_calibration": [2.8, .5, 0., 5.], "steering_max_command": .45,
                  "longitudinal_calibration": {"speed_mps": [0.,5.], "coast_throttle": [0.,.45], "launch_throttle": .5,
                                               "max_throttle": .65, "max_brake": .18, "speed_gain": .45,
                                               "deadband_mps": .05}}
        matrix._validate_actuator_profile(config)
        for key in ("longitudinal_calibration", "steering_max_command"):
            with self.assertRaisesRegex(ValueError, "require measured"):
                matrix._validate_actuator_profile({k: v for k,v in config.items() if k != key})
        with self.assertRaisesRegex(ValueError, "must cover"):
            matrix._validate_actuator_profile(dict(config, steering_calibration=[2.8, .5, 0., 6.]))


class InventoryTest(unittest.TestCase):
    def test_exact_frozen_dev10_overlap_and_independent_totals(self):
        data = matrix._json(Path(matrix.__file__).with_name("route_inventory.json"))
        rows = data["routes"]
        self.assertEqual(len({row["route_id"] for row in rows}), 220)
        self.assertEqual({row["dev_id"] for row in data["dev10_overlap"]}, {
            "3514", "3255", "26405", "25381", "25378", "25424", "2091", "27494", "17569", "28198",
        })
        self.assertTrue(all(row["by_id"] and row["same_content_at_same_id"] and row["matrix_ids_by_content"] == [row["dev_id"]]
                            for row in data["dev10_overlap"]))
        self.assertEqual(sum(not row["tuning"] for row in rows), 210)
        self.assertEqual(sum(row["conflict_slice"] and not row["tuning"] for row in rows), 167)

    def test_content_digest_ignores_only_route_id_and_formatting(self):
        route = ET.fromstring('<route id="1" town="X"><waypoints><p x="1"/><p x="2"/></waypoints><s id="scenario-A"/></route>')
        formatted = ET.fromstring('<route town="X" id="2">\n<waypoints><p x="1"/><p x="2"/></waypoints><s id="scenario-A"/></route>')
        self.assertEqual(matrix._content(route), matrix._content(formatted))
        formatted.find("s").set("id", "scenario-B")
        self.assertNotEqual(matrix._content(route), matrix._content(formatted))
        formatted.find("s").set("id", "scenario-A")
        formatted.find("waypoints")[:] = reversed(formatted.find("waypoints")[:])
        self.assertNotEqual(matrix._content(route), matrix._content(formatted))


if __name__ == "__main__":
    unittest.main()
