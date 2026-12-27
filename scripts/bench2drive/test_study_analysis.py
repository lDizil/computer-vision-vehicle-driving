import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from study.analysis import analyze
from study.route_attempts import Route, load_episode, load_plan
from study.route_inference import RoutePair, conclusions, estimate, holm
from study.route_results import logged_agent_deadline, read_evaluator
from study.route_trace import compare_traces, read_trace


def write_json(path, value):
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def route_record(route_id, route_status, contact, progress=None, entry_status="Finished"):
    progress = progress if progress is not None else (100 if route_status in {"Completed", "Perfect"} else 20)
    return {"entry_status": entry_status, "_checkpoint": {"progress": [1, 1], "records": [{
        "route_id": f"RouteScenario_{route_id}_rep0", "town_name": "Town13", "index": 0, "status": route_status,
        "scores": {"score_composed": progress * (.5 if contact else 1), "score_route": progress},
        "infractions": {"collisions_layout": [], "collisions_vehicle": [],
                        "collisions_pedestrian": ["event"] if contact else [], "route_timeout": [],
                        "vehicle_blocked": ["event"] if "got blocked" in route_status else []},
    }]}}


def write_attempt(run, route, mode, route_status="Perfect", *, contact=False, seed=0, number=1, technical=False):
    folder = run / "episodes" / str(route) / str(seed) / mode / f"attempt-{number:04d}"
    folder.mkdir(parents=True)
    if technical:
        digest, status, raw_status = None, "technical_failure", None
    else:
        raw_status = route_status
        digest = write_json(folder / "evaluator.json", route_record(route, route_status, contact))
        status = "completed" if route_status in {"Completed", "Perfect"} else "agent_failure"
    write_json(folder / "attempt.json", {"schema_version": 1, "route_id": str(route), "seed": seed, "mode": mode,
                                        "attempt": number, "status": status, "exit_code": None if technical else 0,
                                        "failure_stage": "spawn" if technical else None,
                                        "evaluator_record_status": raw_status, "evaluator_sha256": digest})
    return folder


def write_trace(folder, start_frame, mode, brake, *, tail_observation="c", include_failure=False,
                correct_join=True, slow=False, ambiguous=False):
    callback = []
    worker = []
    for offset in range(3):
        frame = start_frame + offset
        wire = ("a" if mode == "A" else "b") * 64
        callback.append({"frame_id": frame, "sim_time_s": (start_frame + offset) * .05,
                         "observation_sha256": (tail_observation if offset == 2 else "d") * 64,
                         "wire_sha256": wire, "command": {"kind": "new_plan", "id": str(frame),
                                                           "values": [.2, brake if offset == 1 else 0., 0.]}})
        if include_failure and offset == 2:
            callback[-1].update(command={"kind": "none", "values": None}, transport_status="reply_deadline")
        nominate = slow and offset == 1
        data = {"frame": frame, "source_sha256": wire if correct_join else "f" * 64,
                "fast_candidates_sha256": "0" * 64, "fast_choice_id": "lead",
                "selected_id": "other" if nominate else "lead", "study_mode": mode,
                "trigger": "launched" if nominate else "disabled",
                "slow_disposition": "applied" if nominate else "not_requested", "worker_status": "ready",
                "control": [0., .2, brake if offset == 1 else 0.]}
        if nominate:
            data.update(safety_veto="applied", slow_proposed_id="other",
                        lease={"control": [0., .2, brake if ambiguous else 0.]})
        worker.append("MV_FRAME_TRACE " + json.dumps(data))
    (folder / "trace.jsonl").write_text("\n".join(json.dumps(row) for row in callback) + "\n")
    (folder / "worker.log").write_text("model: loaded\n" + "\n".join(worker) + "\n")


class OfficialRecordTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.run_dir = Path(work.name)
        self.path = self.run_dir / "evaluator.json"

    def test_completion_and_contact_are_distinct(self):
        write_json(self.path, route_record("3255", "Completed", True))
        result = read_evaluator(self.path, "3255", "Town13")
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.contacted)
        self.assertFalse(result.success)
        self.assertEqual(result.driving_score, 50)

    def test_actor_stall_deadline_and_simulator_crash_are_not_interchangeable(self):
        for status in ("Agent got blocked", "TickRuntime", "Agent crashed", "Agent timed out"):
            write_json(self.path, route_record("3255", "Failed - " + status, False, entry_status="Started"))
            result = read_evaluator(self.path, "3255")
            self.assertEqual(result.status, "agent_failure")
            self.assertFalse(result.success)
        write_json(self.path, route_record("3255", "Failed - Simulation crashed", False, entry_status="Crashed"))
        log = self.run_dir / "evaluator.log"
        log.write_text("RuntimeError: The simulation took longer than 60.0s to update\n")
        self.assertFalse(logged_agent_deadline(log))
        self.assertEqual(read_evaluator(self.path, "3255").status, "needs_technical_review")
        log.write_text("RuntimeError: Agent took longer than 60.0s to send its command\n\x1b[0m\n")
        self.assertTrue(logged_agent_deadline(log))
        self.assertEqual(read_evaluator(self.path, "3255").status, "agent_failure")

    def test_contact_is_not_laundered_as_infrastructure(self):
        write_json(self.path, route_record("3255", "Failed - Simulation crashed", True, entry_status="Crashed"))
        result = read_evaluator(self.path, "3255")
        self.assertEqual(result.status, "agent_failure")
        self.assertTrue(result.contacted)

    def test_missing_collision_field_or_wrong_route_is_invalid(self):
        document = route_record("3255", "Perfect", False)
        write_json(self.path, document)
        with self.assertRaisesRegex(ValueError, "repetition mismatch"):
            read_evaluator(self.path, "3256")
        document["_checkpoint"]["records"][0]["infractions"].pop("collisions_layout")
        write_json(self.path, document)
        with self.assertRaisesRegex(ValueError, "infraction lists"):
            read_evaluator(self.path, "3255")


class PairedInferenceTest(unittest.TestCase):
    def test_routes_are_resampled_as_clusters_and_rare_contacts_widen_ratio(self):
        pairs = [RoutePair(str(route), seed, route == 0, False) for route in range(5) for seed in range(5)]
        data = estimate(pairs, good_event=False, relative=True)
        self.assertEqual(data["bootstrap_samples"], 10_000)
        self.assertEqual(data["paired_routes"], 5)
        self.assertEqual(data["matched_pairs"], 25)
        self.assertEqual(data["difference_pp"], -20)
        self.assertEqual(data["ratio"], 0)
        self.assertIsNone(data["ratio_ci95"]["upper"])
        self.assertTrue(data["ratio_ci95"]["upper_unbounded"])
        self.assertGreater(data["bootstrap_draws_without_base_events"], 3_000)
        self.assertEqual(data["leave_one_route_out"]["removals_with_undefined_ratio"], 1)
        self.assertEqual(data, estimate(pairs, False, True))

    def test_zero_baseline_and_attrition_are_explicit(self):
        pairs = [RoutePair("1", 0, False, True), RoutePair("2", 0, False, False),
                 RoutePair("3", 0, True, None, "base:agent_failure;alternative:missing"),
                 RoutePair("4", 0, None, None, "base:missing;alternative:missing")]
        result = estimate(pairs, False, True)
        self.assertIsNone(result["ratio"])
        self.assertEqual(result["ratio_reason"], "zero_base_contacts")
        self.assertEqual(result["difference_pp"], 50)
        self.assertEqual(result["missing_pair_sensitivity"]["difference_range_pp"], [-25, 50])
        self.assertEqual(result["missing_pair_sensitivity"]["ratio_range"]["upper"], 3)
        self.assertEqual(sum(result["excluded_by_reason"].values()), 2)

    def test_pass_requires_interval_and_full_verified_official_scope(self):
        advantages = [RoutePair(str(r), s, True, False) for r in range(8) for s in range(5)]
        contact = estimate(advantages, False, True)
        success = estimate([RoutePair(p.route_id, p.seed, False, True) for p in advantages], True, False)
        self.assertEqual([x["status"] for x in conclusions(contact, success, True, 40, 40)], ["met", "met"])
        self.assertEqual(conclusions(contact, success, False, 40, 40)[0]["status"], "undetermined")
        self.assertEqual(conclusions(contact, success, True, 39, 40)[0]["reason"], "causal_prefix_not_verified_for_all_pairs")
        reverse = estimate([RoutePair(p.route_id, p.seed, True, True) for p in advantages], False, True)
        self.assertEqual(conclusions(reverse, success, True, 40, 40)[0]["status"], "not_met")

    def test_holm_counts_predeclared_but_unavailable_hypothesis(self):
        adjusted = holm({"a": .01, "b": .04, "c": None})
        self.assertAlmostEqual(adjusted["a"], .03)
        self.assertAlmostEqual(adjusted["b"], .08)
        self.assertIsNone(adjusted["c"])


class AnalysisPipelineTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.run_dir = Path(work.name)
        self.output = self.run_dir / "tables"

    def test_matrix_pipeline_separates_tuning_missing_and_real_agent_failure(self):
        routes = [{"route_id": str(r), "town": "Town13", "scenario_types": ["Side"],
                   "conflict_slice": True, "tuning": r == 9} for r in (1, 2, 9)]
        write_json(self.run_dir / "manifest.json", {"schema_version": 1, "routes": routes,
                   "seeds": [0], "modes": list("ABCD"), "profile": "matrix", "scope": "synthetic_fixture",
                   "qualification": {"status": "unqualified"}})
        a = write_attempt(self.run_dir, 1, "A", "Completed", contact=True)
        write_attempt(self.run_dir, 1, "B", "Failed - Agent got blocked")
        write_attempt(self.run_dir, 1, "C", "Completed", contact=True)
        write_attempt(self.run_dir, 1, "D", technical=True)
        d = write_attempt(self.run_dir, 1, "D", number=2)
        write_trace(a, 100, "A", 0., tail_observation="a")
        write_trace(d, 1700, "D", .15, tail_observation="b", slow=True)
        write_attempt(self.run_dir, 2, "A")
        write_attempt(self.run_dir, 2, "D", "Failed - TickRuntime")
        write_attempt(self.run_dir, 9, "A", "Completed", contact=True)
        write_attempt(self.run_dir, 9, "D")
        summary = analyze(self.run_dir, self.output)
        self.assertEqual(summary["coverage"]["all"]["planned_episodes"], 12)
        self.assertEqual(summary["coverage"]["all"]["technical_attempts_including_retries"], 1)
        self.assertEqual(summary["coverage"]["all"]["agent_failure"], 2)
        self.assertEqual(summary["coverage"]["all"]["missing"], 4)
        self.assertEqual(summary["coverage"]["independent_all"]["terminal_agent_outcomes"], 6)
        self.assertEqual(summary["criteria"][0]["status"], "undetermined")
        effects = {row["comparison"]: row for row in summary["paired_estimates"]
                   if row["endpoint"] == "independent_conflict_contact"}
        self.assertEqual(effects["D-A"]["matched_pairs"], 2)
        self.assertEqual(effects["D-A"]["base_events"], 1)
        self.assertEqual(effects["D-A"]["difference_pp"], -50)
        with (self.output / "pairs.csv").open() as stream:
            pair = next(row for row in csv.DictReader(stream) if row["comparison"] == "D-A" and row["route_id"] == "1")
        self.assertEqual(pair["prefix_status"], "verified")
        self.assertEqual(pair["first_differing_relative_tick"], "1")
        self.assertEqual(pair["contact_transition"], "improved")
        self.assertEqual(pair["alternative_attempt_path"], "episodes/1/0/D/attempt-0002")

    def test_retry_after_agent_failure_is_invalid_not_overwritten(self):
        write_attempt(self.run_dir, 1, "A", "Failed - Agent got blocked")
        write_attempt(self.run_dir, 1, "A", number=2)
        result = load_episode(self.run_dir, Route("1", "Town13", ("Side",), True, False), 0, "A")
        self.assertEqual(result.status, "invalid")
        self.assertEqual(result.reason, "retry_after_nonretryable_attempt")
        self.assertEqual(result.attempts[0].status, "agent_failure")
        self.assertIsNone(result.outcome)

    def test_conflicting_raw_record_digest_is_invalid(self):
        path = write_attempt(self.run_dir, 1, "A")
        route = Route("1", "Town13", ("Side",), True, False)
        write_json(path / "evaluator.json", route_record(1, "Completed", True))
        attempt = load_episode(self.run_dir, route, 0, "A")
        self.assertEqual(attempt.status, "invalid")
        self.assertIn("checksum mismatch", attempt.reason)

    def test_trace_tampering_does_not_change_raw_outcome_but_unverifies_pair(self):
        path = write_attempt(self.run_dir, 1, "A")
        write_trace(path, 100, "A", 0.)
        (path / "evaluator.log").write_text("finished\n")
        attempt = path / "attempt.json"
        raw = json.loads(attempt.read_bytes())
        raw["artifact_sha256"] = {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                                  for name in ("trace.jsonl", "worker.log", "evaluator.log")}
        write_json(attempt, raw)
        route = Route("1", "Town13", ("Side",), True, False)
        self.assertEqual(load_episode(self.run_dir, route, 0, "A").representative.trace_integrity, "verified")
        write_trace(path, 100, "A", .1)
        loaded = load_episode(self.run_dir, route, 0, "A")
        self.assertTrue(loaded.outcome.success)
        self.assertEqual(loaded.representative.trace_integrity, "checksum_mismatch")

    def test_causal_prefix_requires_wire_join_and_no_predivergence_gap(self):
        a = write_attempt(self.run_dir, 1, "A")
        d = write_attempt(self.run_dir, 1, "D")
        write_trace(a, 100, "A", 0.)
        write_trace(d, 300, "D", .1, correct_join=False)
        mismatch = compare_traces(read_trace(a), read_trace(d))
        self.assertEqual(mismatch["first_differing_relative_tick"], 1)
        self.assertIn("fast_bank_or_initial_choice_unavailable", mismatch["prefix_status"])
        write_trace(d, 300, "D", 0., include_failure=True)
        short = compare_traces(read_trace(a), read_trace(d))
        self.assertIsNone(short["callback_commands_differ"])
        self.assertIn("callback_command_missing", short["prefix_status"])
        self.assertEqual(read_trace(d).counts()["transport_error_ticks"], 1)

    def test_rounds_callback_control_to_carla_float_before_comparing(self):
        a = write_attempt(self.run_dir, 1, "A")
        d = write_attempt(self.run_dir, 1, "D")
        write_trace(a, 100, "A", .1)
        write_trace(d, 300, "D", .10000000001)
        result = compare_traces(read_trace(a), read_trace(d))
        self.assertEqual(result["prefix_status"], "verified")
        self.assertIs(result["callback_commands_differ"], False)
        self.assertEqual(result["compared_ticks"], 3)

    def test_slow_callback_cannot_be_attributed_if_expired_fallback_has_same_control(self):
        d = write_attempt(self.run_dir, 1, "D")
        write_trace(d, 300, "D", .1, slow=True, ambiguous=True)
        counts = read_trace(d).counts()
        self.assertEqual(counts["slow_launch_ticks"], 1)
        self.assertEqual(counts["slow_intervention_returned_ticks"], 0)
        self.assertEqual(counts["slow_callbacks_ambiguous_fallback"], 1)
        write_trace(d, 300, "D", .1, slow=True, ambiguous=False)
        counts = read_trace(d).counts()
        self.assertEqual(counts["slow_intervention_returned_ticks"], 1)
        self.assertEqual(counts["veto_geometry_nominations"], 1)
        self.assertEqual(counts["new_plan_ticks_different_from_fast"], 1)

    def test_veto_comparison_rejects_mixed_mask_versions_or_thresholds_before_divergence(self):
        c = write_attempt(self.run_dir, 1, "C")
        d = write_attempt(self.run_dir, 1, "D")
        write_trace(c, 100, "C", .2, slow=True)
        write_trace(d, 300, "D", .2, slow=True)
        for folder, threshold in ((d, 0.35), (c, 0.25), (c, 0.35)):
            log = folder / "worker.log"
            updated = []
            for line in log.read_text().splitlines():
                if line.startswith("MV_FRAME_TRACE "):
                    row = json.loads(line.removeprefix("MV_FRAME_TRACE "))
                    row.update(corridor_version="swept-positive-area-v1", occlusion_threshold=threshold)
                    line = "MV_FRAME_TRACE " + json.dumps(row)
                updated.append(line)
            log.write_text("\n".join(updated))
            result = compare_traces(read_trace(c), read_trace(d), compare_slow=True)
            if folder == c and threshold == 0.35:
                self.assertEqual(result["prefix_status"], "verified")
            else:
                self.assertIn("slow_trigger_protocol_differs", result["prefix_status"])

    def test_same_slow_decisions_do_not_hide_different_request_intervals(self):
        c = write_attempt(self.run_dir, 1, "C")
        d = write_attempt(self.run_dir, 1, "D")
        for path, mode, interval in ((c, "C", 250000), (d, "D", 500000)):
            write_trace(path, 100, mode, .1, slow=True)
            log = path / "worker.log"
            log.write_text(log.read_text().replace('"trigger": "launched"',
                f'"trigger": "visibility_cooldown", "visibility_repeat_us": {interval}'))
        self.assertEqual(read_trace(c).counts()["slow_visibility_cooldown_ticks"], 1)
        result = compare_traces(read_trace(c), read_trace(d), compare_slow=True)
        self.assertIn("slow_trigger_protocol_differs", result["prefix_status"])

    def test_veto_comparison_checks_adaptive_policy_before_first_command_difference(self):
        c = write_attempt(self.run_dir, 1, "C")
        d = write_attempt(self.run_dir, 1, "D")
        for path, mode, rise in ((c, "C", 20), (d, "D", 21)):
            write_trace(path, 100, mode, .1, slow=True)
            log = path / "worker.log"
            log.write_text(log.read_text().replace('"trigger": "launched"',
                f'"trigger": "launched", "visibility_rise_pp": {rise}'))
        result = compare_traces(read_trace(c), read_trace(d), compare_slow=True)
        self.assertIn("slow_trigger_protocol_differs", result["prefix_status"])

    def test_safety_veto_pair_flags_predivergence_slow_input_or_nomination_mismatch(self):
        c = write_attempt(self.run_dir, 1, "C")
        d = write_attempt(self.run_dir, 1, "D")
        write_trace(c, 100, "C", .2, slow=True)
        write_trace(d, 300, "D", .1, slow=True)
        self.assertEqual(compare_traces(read_trace(c), read_trace(d), compare_slow=True)["prefix_status"], "verified")
        log = d / "worker.log"
        log.write_text(log.read_text().replace('"slow_proposed_id": "other"', '"slow_proposed_id": null, "occluded_cells": 2'))
        result = compare_traces(read_trace(c), read_trace(d), compare_slow=True)
        self.assertEqual(result["compared_slow_proposals"], 1)
        self.assertIn("slow_nominations_differ", result["prefix_status"])
        self.assertIn("slow_trigger_evidence_differs", result["prefix_status"])

    def test_official_inventory_cannot_be_relabelled_after_outcomes(self):
        inventory_file = Path(__file__).parent / "study" / "route_inventory.json"
        frozen = json.loads(inventory_file.read_bytes())
        m = {**frozen, "profile": "matrix", "scope": "official_bench2drive", "schema_version": 1,
             "seeds": list(range(5)), "modes": list("ABCD"), "qualification": {"status": "official_ready"},
             "track": "SENSORS", "carla_version": "0.9.15", "analysis_seed": 20261207,
             "bootstrap_samples": 10000, "additional_tuning_ledger": {},
             "thresholds": {"contact_ratio_upper": .75, "success_diff_lower_pp": -5},
             "secondary_family": {"pairs": ["B-A", "C-A", "D-C", "D-B"], "adjustment": "Holm",
                                  "endpoints": ["independent_conflict_contact", "independent_success"]}}
        path = self.run_dir / "manifest.json"
        receipt = self.run_dir / "manifest-integrity.json"
        write_json(receipt, {"manifest_sha256": write_json(path, m)})
        self.assertTrue(load_plan(path).qualified_matrix)
        m["routes"][0]["conflict_slice"] = not m["routes"][0]["conflict_slice"]
        write_json(path, m)
        with self.assertRaisesRegex(ValueError, "manifest checksum"):
            load_plan(path)
        write_json(receipt, {"manifest_sha256": write_json(path, m)})
        self.assertFalse(load_plan(path).qualified_matrix)


if __name__ == "__main__":
    unittest.main()
