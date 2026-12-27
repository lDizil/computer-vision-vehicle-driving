"""Reproduce route tables from a frozen Bench2Drive matrix and its raw outputs."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from .route_attempts import coverage, evaluator_columns, load_episode, load_plan
from .route_inference import (ANALYSIS_SEED, BOOTSTRAP_SAMPLES, COMPARISONS, RoutePair,
                              conclusions, estimate, holm)
from .route_results import COLLISION_FIELDS
from .route_trace import RouteTrace, compare_traces, read_trace


_CONTACT = "independent_conflict_contact"
_SUCCESS = "independent_success"
_FRAME_COUNTS = (
    "transport_error_ticks", "worker_joined_ticks", "slow_launch_ticks", "slow_busy_ticks",
    "slow_same_control_ticks", "slow_overlap_cooldown_ticks", "slow_visibility_cooldown_ticks", "slow_wait_or_reply_expired_ticks", "slow_intervention_returned_ticks", "slow_callbacks_ambiguous_fallback",
    "slow_launches_without_confirmed_intervention", "veto_geometry_nominations", "veto_rejected_ticks",
)
_EPISODE_COLUMNS = (
    "route_id", "seed", "mode", "town", "scenario_types", "conflict_slice", "tuning", "status", "reason",
    "attempt_count", "attempt", "attempt_path", "raw_evaluator_json", "evaluator_status", "evaluator_entry_status",
    "driving_score_0_100", "route_progress_pct", "with_contact", "project_success", *COLLISION_FIELDS,
    "route_timeouts", "scenario_timeouts", "vehicle_blocked", "infractions", "trace_status", "trace_integrity",
    "callback_frames", "wire_callback_frames",
    "new_plan_ticks", "held_ticks", "protective_ticks", "protective_brake_bouts", "new_plan_ticks_with_choice",
    "new_plan_ticks_different_from_fast", *_FRAME_COUNTS,
)
_ATTEMPT_COLUMNS = ("route_id", "seed", "mode", "attempt", "status", "reason", "attempt_path", "raw_evaluator_json",
                    "evaluator_status", "evaluator_entry_status", "driving_score_0_100", "route_progress_pct",
                    "with_contact", "project_success", *COLLISION_FIELDS, "route_timeouts", "scenario_timeouts",
                    "vehicle_blocked", "infractions")
_PAIR_COLUMNS = (
    "route_id", "seed", "comparison", "base_mode", "alternative_mode", "conflict_slice", "tuning",
    "base_status", "alternative_status", "base_attempt_path", "alternative_attempt_path", "base_contact",
    "alternative_contact", "base_success", "alternative_success", "contact_transition", "success_transition",
    "matched_outcomes", "prefix_status", "callback_commands_differ", "first_differing_relative_tick",
    "compared_ticks", "matched_fast_ticks", "compared_slow_trigger_ticks", "compared_slow_proposals",
    "unmatched_slow_proposals",
)


def analyze(run: Path, output: Path) -> dict:
    plan = load_plan(run / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    episodes = {(route.route_id, seed, mode): load_episode(run, route, seed, mode)
                for route in plan.routes for seed in plan.seeds for mode in plan.modes}
    comparisons = [(alt, base) for alt, base in COMPARISONS if alt in plan.modes and base in plan.modes]
    scope_keys = {"all": list(episodes),
                  "independent_all": [key for key, e in episodes.items() if not e.route.tuning],
                  "independent_conflict": [key for key, e in episodes.items()
                                           if not e.route.tuning and e.route.conflict_slice]}
    episode_rows, attempt_rows, pair_rows = [], [], []
    pair_endpoints = defaultdict(lambda: defaultdict(list))
    matches = defaultdict(Counter)
    prefix_counts = defaultdict(Counter)
    transitions = defaultdict(Counter)
    for route in plan.routes:
        for seed in plan.seeds:
            same_scenario = {mode: episodes[route.route_id, seed, mode] for mode in plan.modes}
            # One route × seed at a time: raw traces can be large on a complete matrix.
            traces = {}
            for mode, episode in same_scenario.items():
                attempt_rows.extend(_attempt_row(run, episode, attempt) for attempt in episode.attempts)
                attempt = episode.representative
                if attempt is None:
                    trace = RouteTrace("no_attempt")
                elif attempt.trace_integrity == "checksum_mismatch":
                    trace = RouteTrace("trace_checksum_mismatch")
                elif attempt.trace_integrity == "recovered_without_process_exit":
                    trace = RouteTrace("recovered_terminal_without_process_exit")
                elif plan.qualified_matrix and attempt.trace_integrity != "verified":
                    trace = RouteTrace("trace_integrity_unverified")
                else:
                    trace = read_trace(attempt.path)
                traces[mode] = trace
                episode_rows.append(_episode_row(run, episode, trace))
            for alt, base in comparisons:
                label = f"{alt}-{base}"
                row = _pair_row(run, same_scenario[base], same_scenario[alt], traces[base], traces[alt], label)
                pair_rows.append(row)
                if route.tuning:
                    continue
                contact_pair, success_pair = _endpoints(row)
                for endpoint, pair in [(_SUCCESS, success_pair), (_CONTACT, contact_pair)]:
                    if endpoint == _CONTACT and not route.conflict_slice:
                        continue
                    pair_endpoints[label][endpoint].append(pair)
                    key = "contact" if endpoint == _CONTACT else "success"
                    transitions[label, endpoint][row[f"{key}_transition"]] += 1
                    if row["matched_outcomes"]:
                        prefix_counts[label, endpoint][row["prefix_status"]] += 1
                        if row["prefix_status"] == "verified":
                            matches[label][endpoint] += 1
    estimate_rows, by_seed, adjusted = _summarize_pairs(pair_endpoints, prefix_counts, transitions, plan.seeds, comparisons)
    modes = _by_mode(episodes, episode_rows, scope_keys, plan.modes, plan.seeds)
    lookup = {(row["comparison"], row["endpoint"]): row for row in estimate_rows}
    empty_contact, empty_success = estimate([], False, True), estimate([], True, False)
    criteria = conclusions(lookup.get(("D-A", _CONTACT), empty_contact),
                           lookup.get(("D-A", _SUCCESS), empty_success), plan.qualified_matrix,
                           matches["D-A"][_CONTACT], matches["D-A"][_SUCCESS])
    summary = {
        "schema_version": 1, "scope": plan.scope, "profile": plan.profile,
        "qualification": plan.qualification, "qualified_official_matrix": plan.qualified_matrix,
        "manifest_sha256": plan.manifest_sha256, "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "analysis_seed": ANALYSIS_SEED, "planned_modes": list(plan.modes), "planned_seeds": list(plan.seeds),
        "route_count": len(plan.routes), "excluded_tuning_routes": sum(route.tuning for route in plan.routes),
        "coverage": {label: coverage([episodes[key] for key in keys]) for label, keys in scope_keys.items()},
        "criteria": criteria, "paired_estimates": estimate_rows, "paired_estimates_by_seed": by_seed,
        "secondary_holm_adjusted_p": adjusted, "mode_metrics": modes,
        "interpretation": {
            "outcome_denominator": "one terminal official record per route × seed × mode, regardless of agent exit code",
            "bootstrap_denominator": "completed matched route × seed pairs; resample entire route clusters; exclude tuning routes",
            "project_success": "Perfect/Completed with 100% progress, zero contacts, no route timeout or blocked vehicle",
            "official_contact": "one or more recorded layout, pedestrian or vehicle collision events in a terminal evaluator record",
            "pair_prefix": "identical observed inputs, Fast candidate bank and initial choice through first differing callback command",
            "timing_criteria": "outside this route analysis; use independent continuous-load diagnostics",
            "caveat": "A callback control is not proof of physics application. Paired estimates are descriptive when qualification, full endpoint coverage or prefix verification is missing.",
        },
    }
    _write_csv(output / "episodes.csv", _EPISODE_COLUMNS, episode_rows)
    _write_csv(output / "attempts.csv", _ATTEMPT_COLUMNS, attempt_rows)
    _write_csv(output / "pairs.csv", _PAIR_COLUMNS, pair_rows)
    _write_dynamic(output / "mode-metrics.csv", modes)
    _write_dynamic(output / "paired-estimates.csv", estimate_rows, ("comparison", "endpoint"))
    _write_dynamic(output / "paired-estimates-by-seed.csv", by_seed, ("comparison", "endpoint", "seed"))
    _write_dynamic(output / "criteria.csv", criteria)
    _write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(_brief(summary, pair_rows), encoding="utf-8")
    return summary


def _attempt_row(run, episode, attempt):
    path = attempt.path.relative_to(run)
    return {**episode.identity(), "attempt": attempt.number, "attempt_path": str(path),
            "status": attempt.status, "reason": attempt.reason,
            "raw_evaluator_json": str(path / "evaluator.json") if (attempt.path / "evaluator.json").is_file() else None,
            **evaluator_columns(attempt.evaluator)}


def _episode_row(run, episode, trace):
    row = _attempt_row(run, episode, episode.representative) if episode.representative else episode.identity()
    return {**row, "status": episode.status, "reason": episode.reason, "town": episode.route.town,
            "scenario_types": ";".join(episode.route.scenario_types), "conflict_slice": episode.route.conflict_slice,
            "tuning": episode.route.tuning, "attempt_count": len(episode.attempts),
            "trace_status": trace.status,
            "trace_integrity": episode.representative.trace_integrity if episode.representative else None,
            **trace.counts()}


def _pair_row(run, base, alt, b_trace, a_trace, label):
    b, a = base.outcome, alt.outcome
    pair_trace = compare_traces(b_trace, a_trace, compare_slow=(label == "D-C"))
    kinds = {"contact": (b.contacted if b else None, a.contacted if a else None, False),
             "success": (b.success if b else None, a.success if a else None, True)}
    out = {"route_id": base.route.route_id, "seed": base.seed, "comparison": label, "base_mode": base.mode,
           "alternative_mode": alt.mode, "conflict_slice": base.route.conflict_slice, "tuning": base.route.tuning,
           "base_status": base.status, "alternative_status": alt.status, "matched_outcomes": b is not None and a is not None,
           "base_attempt_path": str(base.representative.path.relative_to(run)) if base.representative else None,
           "alternative_attempt_path": str(alt.representative.path.relative_to(run)) if alt.representative else None,
           **pair_trace}
    for key, (base_value, alt_value, good) in kinds.items():
        out[f"base_{key}"] = base_value
        out[f"alternative_{key}"] = alt_value
        if base_value is None or alt_value is None:
            transition = "outcome_unavailable"
        elif base_value != alt_value:
            transition = "improved" if alt_value == good else "worsened"
        elif pair_trace["callback_commands_differ"] is True:
            transition = "outcome_unchanged_control_changed"
        elif pair_trace["callback_commands_differ"] is False:
            transition = "outcome_unchanged_control_unchanged"
        else:
            transition = "outcome_unchanged_control_unknown"
        out[f"{key}_transition"] = transition
    return out


def _endpoints(row):
    lost = None if row["matched_outcomes"] else f"base:{row['base_status']};alternative:{row['alternative_status']}"
    return (RoutePair(row["route_id"], row["seed"], row["base_contact"], row["alternative_contact"], lost),
            RoutePair(row["route_id"], row["seed"], row["base_success"], row["alternative_success"], lost))


def _summarize_pairs(pair_endpoints, prefixes, transitions, seeds, comparisons):
    paired, by_seed = [], []
    # All eight hypotheses stay in the Holm family even when no data are available for one.
    secondary = {f"{alt}-{base}:{endpoint}": None for alt, base in COMPARISONS[1:] for endpoint in (_CONTACT, _SUCCESS)}
    for alt, base in comparisons:
        label = f"{alt}-{base}"
        for endpoint in (_CONTACT, _SUCCESS):
            pairs = pair_endpoints[label][endpoint]
            relative = endpoint == _CONTACT
            data = estimate(pairs, not relative, relative)
            item = {"comparison": label, "endpoint": endpoint, **data,
                    "prefix_statuses_among_matched_pairs": dict(sorted(prefixes[label, endpoint].items())),
                    "outcome_and_callback_command_transitions": dict(sorted(transitions[label, endpoint].items()))}
            paired.append(item)
            if label != "D-A":
                secondary[f"{label}:{endpoint}"] = data["p_cluster_sign_flip_two_sided"]
            for seed in seeds:
                seed_data = estimate([p for p in pairs if p.seed == seed], not relative, relative, bootstrap=False)
                by_seed.append({"comparison": label, "endpoint": endpoint, "seed": seed, **seed_data})
    adjusted = holm(secondary)
    for row in paired:
        row["holm_adjusted_p"] = adjusted.get(f"{row['comparison']}:{row['endpoint']}")
    return paired, by_seed, adjusted


def _by_mode(episodes, rows, scopes, modes, seeds):
    results = []
    indexed = {(r["route_id"], r["seed"], r["mode"]): r for r in rows}
    for label, keys in scopes.items():
        for mode in modes:
            for seed in (None, *seeds):
                picked = [k for k in keys if k[2] == mode and (seed is None or k[1] == seed)]
                data = [episodes[k] for k in picked]
                terminal = [e.outcome for e in data if e.outcome]
                trace = [indexed[k] for k in picked if indexed[k].get("callback_frames")]
                callback_n = sum(r["callback_frames"] for r in trace)
                eligible_n = sum(r["new_plan_ticks_with_choice"] for r in trace)
                changes = sum(r["new_plan_ticks_different_from_fast"] for r in trace)
                contact_n = sum(r.contacted for r in terminal)
                success_n = sum(r.success for r in terminal)
                rows_pct = {"mode": mode, "slice": label, "seed": seed, **coverage(data),
                            "contact_episodes": contact_n, "contact_fraction": contact_n / len(terminal) if terminal else None,
                            "successful_episodes": success_n, "success_fraction": success_n / len(terminal) if terminal else None,
                            "mean_driving_score_0_100": mean(r.driving_score for r in terminal) if terminal else None,
                            "mean_route_progress_pct": mean(r.progress_pct for r in terminal) if terminal else None,
                            "timeout_episodes": sum(bool(r.infractions["route_timeout"]) or r.route_status.endswith("TickRuntime")
                                                    or r.route_status.endswith("Agent timed out") or "watchdog timeout" in r.reason
                                                    for r in terminal),
                            "scenario_timeout_episodes": sum(bool(r.infractions.get("scenario_timeouts")) for r in terminal),
                            "blocked_episodes": sum(bool(r.infractions.get("vehicle_blocked")) for r in terminal),
                            "valid_callback_traces": len(trace), "traced_callback_frames": callback_n,
                            "traced_wire_callback_frames": sum(r["wire_callback_frames"] for r in trace),
                            "protective_brake_bouts": sum(r["protective_brake_bouts"] for r in trace) if trace else None,
                            "protective_ticks": sum(r["protective_ticks"] for r in trace) if trace else None,
                            "protective_fraction_of_callback_ticks": sum(r["protective_ticks"] for r in trace) / callback_n if callback_n else None,
                            "new_plan_ticks_with_logged_choice": eligible_n,
                            "new_plan_ticks_changed_from_fast": changes if eligible_n else None,
                            "changed_fraction_of_logged_plan_ticks": changes / eligible_n if eligible_n else None,
                            **{f"{kind}_episodes": sum(bool(r.infractions[kind]) for r in terminal) for kind in COLLISION_FIELDS}}
                for name in _FRAME_COUNTS:
                    available = [r for r in trace if r.get(name) is not None]
                    rows_pct[name] = sum(r[name] for r in available) if available else None
                    rows_pct[f"{name}_classifiable_traces"] = len(available)
                for metric, denominator in (
                    ("slow_launch_ticks", "worker_joined_ticks"),
                    ("slow_busy_ticks", "worker_joined_ticks"),
                    ("slow_visibility_cooldown_ticks", "worker_joined_ticks"),
                    ("slow_overlap_cooldown_ticks", "worker_joined_ticks"),
                    ("slow_wait_or_reply_expired_ticks", "slow_launch_ticks"),
                    ("slow_intervention_returned_ticks", "slow_launch_ticks"),
                    ("slow_launches_without_confirmed_intervention", "slow_launch_ticks"),
                    ("veto_rejected_ticks", "veto_geometry_nominations"),
                    ("transport_error_ticks", "traced_callback_frames"),
                ):
                    numerator = rows_pct[metric]
                    divisor = rows_pct[denominator]
                    rows_pct[f"{metric}_per_{denominator}"] = numerator / divisor if numerator is not None and divisor else None
                rows_pct["slow_launch_ticks_per_all_traced_callback_frames_if_worker_complete"] = (
                    rows_pct["slow_launch_ticks"] / callback_n if callback_n and rows_pct["slow_launch_ticks"] is not None
                    and rows_pct["worker_joined_ticks"] == rows_pct["traced_wire_callback_frames"] else None)
                results.append(rows_pct)
    return results


def _brief(summary, pairs):
    count = summary["coverage"]["all"]
    lines = ["# Bench2Drive: сводка прогона", "",
             f"Профиль `{summary['profile']}`, источник `{summary['scope']}`, стенд `{summary['qualification']}`.",
             f"Эпизодов с исходом: {count['terminal_agent_outcomes']} из {count['planned_episodes']}. "
             f"Официально доведены до финиша: {count['completed']}, исходов отказа агента: {count['agent_failure']}; "
             f"технических: {count['technical_failure']}, отсутствуют: {count['missing']}, "
             f"не закончены: {count['incomplete']}, испорчены: {count['invalid']}.", "",
             f"Из независимой оценки исключено маршрутов настройки: {summary['excluded_tuning_routes']}.", "",
             "| Критерий | Оценка | 95% интервал | Пары | Статус |", "| --- | ---: | --- | ---: | --- |"]
    for row in summary["criteria"]:
        ci = row["ci95"]
        interval = "—" if ci is None else f"[{_num(ci['lower'], '∞')}; {_num(ci['upper'], '∞')}]"
        lines.append(f"| `{row['criterion']}` ({row['operator']} {row['threshold']:g}) | {_num(row['estimate'])} | "
                     f"{interval} | {row['matched_pairs']}/{row['planned_pairs']} | `{row['status']}` (`{row['reason']}`) |")
    lines.extend(["", "Пороги времени проверяются отдельным непрерывным тестом. Возвращённая команда callback сама по себе не подтверждает её применение в физике.", "", "## Примеры пар", ""])
    included = 0
    for comparison in sorted({p["comparison"] for p in pairs}):
        for endpoint in ("contact", "success"):
            for result in ("improved", "worsened", "outcome_unchanged_control_changed"):
                row = next((p for p in pairs if p["comparison"] == comparison and not p["tuning"]
                            and (endpoint != "contact" or p["conflict_slice"]) and p[f"{endpoint}_transition"] == result), None)
                if row:
                    included += 1
                    lines.append(f"- {comparison}, {endpoint}, `{result}`: маршрут {row['route_id']}, seed {row['seed']}, "
                                 f"префикс `{row['prefix_status']}`. Сырые пути — в `pairs.csv`.")
    if not included:
        lines.append("Нет пар с измеренными изменениями исхода или команды.")
    return "\n".join(lines) + "\n"


def _num(value, missing="—"):
    return missing if value is None else f"{value:.4g}"


def _write_dynamic(path, rows, columns=()):
    fields = (*columns, *(key for key in dict.fromkeys(k for row in rows for k in row) if key not in columns))
    _write_csv(path, fields, rows)


def _write_csv(path, fields, rows):
    def cell(value):
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return value

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="directory containing manifest.json and episodes/")
    parser.add_argument("--output", type=Path, help="default: RUN/analysis (only generated files are replaced)")
    args = parser.parse_args(argv)
    try:
        analyze(args.run, args.output or args.run / "analysis")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"analysis: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
