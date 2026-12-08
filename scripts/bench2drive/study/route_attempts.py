"""Join a frozen plan to immutable per-episode evaluator attempts."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from .route_inference import ANALYSIS_SEED, BOOTSTRAP_SAMPLES, COMPARISONS, CONTACT_TARGET, SUCCESS_MARGIN_PP
from .route_results import COLLISION_FIELDS, EvaluatorResult, read_evaluator


_ROUTE_ID = re.compile(r"[0-9]+")
_ATTEMPT_NAME = re.compile(r"attempt-([0-9]{4,})")
_MODES = ("A", "B", "C", "D")
_OUTCOME = {"completed", "agent_failure"}


@dataclass(frozen=True)
class Route:
    route_id: str
    town: str
    scenario_types: tuple[str, ...]
    conflict_slice: bool
    tuning: bool


@dataclass(frozen=True)
class Plan:
    routes: tuple[Route, ...]
    seeds: tuple[int, ...]
    modes: tuple[str, ...]
    profile: str
    scope: str
    qualification: str
    manifest_sha256: str
    qualified_matrix: bool


@dataclass(frozen=True)
class Attempt:
    path: Path
    number: int
    status: str
    reason: str
    evaluator: EvaluatorResult | None = None
    trace_integrity: str = "unverified_metadata"


@dataclass(frozen=True)
class Episode:
    route: Route
    seed: int
    mode: str
    status: str
    reason: str
    attempts: tuple[Attempt, ...]
    representative: Attempt | None = None

    @property
    def outcome(self) -> EvaluatorResult | None:
        return self.representative.evaluator if self.representative and self.status in _OUTCOME else None

    def identity(self) -> dict:
        return {"route_id": self.route.route_id, "seed": self.seed, "mode": self.mode}


def load_plan(path: Path) -> Plan:
    source = path.read_bytes()
    manifest_digest = hashlib.sha256(source).hexdigest()
    receipt = path.with_name("manifest-integrity.json")
    try:
        raw = json.loads(source)
        if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
            raise ValueError("unsupported manifest schema_version")
        if not all(isinstance(raw[key], list) for key in ("routes", "seeds", "modes")):
            raise ValueError("routes, seeds and modes must be arrays")
        routes = tuple(_parse_route(route) for route in raw["routes"])
        seeds = tuple(raw["seeds"])
        modes = tuple(raw["modes"])
        if not routes or len({route.route_id for route in routes}) != len(routes):
            raise ValueError("empty or duplicate route list")
        if not seeds or not all(type(seed) is int and seed >= 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("seed list must consist of distinct nonnegative integers")
        if not modes or not all(mode in _MODES for mode in modes) or len(set(modes)) != len(modes):
            raise ValueError("mode list must consist of distinct A/B/C/D labels")
        profile, scope = raw["profile"], raw["scope"]
        qualification = raw["qualification"]["status"]
        if profile not in {"smoke", "dev10", "matrix"} or scope not in {"official_bench2drive", "synthetic_fixture"}:
            raise ValueError("unknown study profile or scope")
        if qualification not in {"unqualified", "official_ready"}:
            raise ValueError("unknown qualification status")
        if receipt.is_file() and json.loads(receipt.read_bytes()) != {"manifest_sha256": manifest_digest}:
            raise ValueError("manifest checksum does not match the freeze receipt")
        if (raw.get("analysis_seed", ANALYSIS_SEED) != ANALYSIS_SEED
                or raw.get("bootstrap_samples", BOOTSTRAP_SAMPLES) != BOOTSTRAP_SAMPLES):
            raise ValueError("manifest inference parameters do not match the preregistered protocol")
        planned = len(seeds) * len(modes) * len(routes)
        if raw.get("planned_episodes", planned) != planned:
            raise ValueError("planned_episodes does not match route × seed × mode")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    qualified = (profile == "matrix" and scope == "official_bench2drive" and qualification == "official_ready"
                 and receipt.is_file() and len(routes) == 220 and set(seeds) == set(range(5)) and set(modes) == set(_MODES)
                 and _matches_inventory(raw))
    return Plan(routes, seeds, modes, profile, scope, qualification, manifest_digest, qualified)


def load_episode(run: Path, route: Route, seed: int, mode: str) -> Episode:
    path = run / "episodes" / route.route_id / str(seed) / mode
    attempts = sorted((int(match[1]), child) for child in path.glob("attempt-*")
                      if (match := _ATTEMPT_NAME.fullmatch(child.name)))
    if not attempts:
        return Episode(route, seed, mode, "missing", "no_attempt", ())
    parsed = tuple(_read_attempt(p, route, seed, mode, number) for number, p in attempts)
    if [a.number for a in parsed] != list(range(1, len(parsed) + 1)):
        return Episode(route, seed, mode, "invalid", "nonconsecutive_or_duplicate_attempt_numbers", parsed)
    terminal = next((a for a in parsed if a.status != "technical_failure"), None)
    if terminal and terminal.number != len(parsed):
        return Episode(route, seed, mode, "invalid", "retry_after_nonretryable_attempt", parsed)
    representative = terminal or parsed[-1]
    return Episode(route, seed, mode, representative.status, representative.reason, parsed, representative)


def evaluator_columns(result: EvaluatorResult | None) -> dict:
    if result is None:
        return {}
    return {"evaluator_status": result.route_status, "evaluator_entry_status": result.entry_status,
            "driving_score_0_100": result.driving_score, "route_progress_pct": result.progress_pct,
            "with_contact": result.contacted if result.status in _OUTCOME or result.contacted else None,
            "project_success": result.success if result.status in _OUTCOME else None,
            "route_timeouts": len(result.infractions["route_timeout"]),
            "scenario_timeouts": len(result.infractions.get("scenario_timeouts", ())),
            "vehicle_blocked": len(result.infractions.get("vehicle_blocked", ())),
            "infractions": json.dumps(result.infractions, ensure_ascii=False, sort_keys=True),
            **{name: len(result.infractions[name]) for name in COLLISION_FIELDS}}


def _parse_route(raw: dict) -> Route:
    route_id, town = raw["route_id"], raw["town"]
    types = raw["scenario_types"]
    conflict, tuning = raw["conflict_slice"], raw["tuning"]
    if (not isinstance(route_id, str) or not _ROUTE_ID.fullmatch(route_id) or not isinstance(town, str) or not town
            or not isinstance(types, list) or not types or any(not isinstance(kind, str) or not kind for kind in types)
            or type(conflict) is not bool or type(tuning) is not bool):
        raise ValueError("malformed route inventory row")
    return Route(route_id, town, tuple(types), conflict, tuning)


def _matches_inventory(manifest: dict) -> bool:
    try:
        frozen = json.loads(Path(__file__).with_name("route_inventory.json").read_bytes())
        if (frozen["xml_sha256"] != manifest["xml_sha256"] or
                frozen["bench2drive_revision"] != manifest["bench2drive_revision"] or
                frozen["conflict_scenario_types"] != manifest["conflict_scenario_types"] or
                frozen["dev10_overlap"] != manifest["dev10_overlap"] or
                manifest["track"] != "SENSORS" or manifest["carla_version"] != "0.9.15" or
                manifest["analysis_seed"] != ANALYSIS_SEED or manifest["bootstrap_samples"] != BOOTSTRAP_SAMPLES or
                manifest["thresholds"]["contact_ratio_upper"] != CONTACT_TARGET or
                manifest["thresholds"]["success_diff_lower_pp"] != SUCCESS_MARGIN_PP or
                manifest["secondary_family"] != {"pairs": [f"{a}-{b}" for a, b in COMPARISONS[1:]],
                                                  "endpoints": ["independent_conflict_contact", "independent_success"],
                                                  "adjustment": "Holm"}):
            return False
        keys = ("town", "scenario_types", "conflict_slice", "content_sha256")
        by_id = {row["route_id"]: row for row in frozen["routes"]}
        ledger = manifest["additional_tuning_ledger"]
        exclusions = {key: set(reasons) for key, reasons in frozen["exclusion_reasons"].items()}
        for key, reason in ledger.items():
            if not isinstance(reason, str) or not reason.strip():
                return False
            same = (route for route, row in by_id.items() if row["content_sha256"] == by_id[key]["content_sha256"])
            for other in same:
                exclusions.setdefault(other, set()).add(f"Tuning:{key}: {reason}")
        return (len(by_id) == 220 and set(by_id) == {row["route_id"] for row in manifest["routes"]}
                and exclusions == {key: set(reasons) for key, reasons in manifest["exclusion_reasons"].items()}
                and all(all(row[key] == by_id[row["route_id"]][key] for key in keys)
                        and row["tuning"] == (row["route_id"] in exclusions)
                        for row in manifest["routes"]))
    except (AttributeError, OSError, KeyError, TypeError, ValueError):
        return False


def _read_attempt(path: Path, route: Route, seed: int, mode: str, number: int) -> Attempt:
    official = path / "evaluator.json"
    result, evaluator_error = None, None
    if official.is_file():
        try:
            result = read_evaluator(official, route.route_id, route.town)
        except ValueError as exc:
            evaluator_error = str(exc)
    try:
        metadata = path / "attempt.json"
        if not metadata.is_file():
            return _reviewed_or_incomplete(path, route, seed, mode, number, result, "attempt_not_finalized")
        raw = json.loads(metadata.read_text(encoding="utf-8"))
        if (type(raw["schema_version"]) is not int or raw["schema_version"] != 1
                or raw["route_id"] != route.route_id or type(raw["seed"]) is not int or raw["seed"] != seed
                or raw["mode"] != mode or type(raw["attempt"]) is not int or raw["attempt"] != number):
            raise ValueError("attempt metadata key mismatch")
        digest = _checksum(official)
        if raw["evaluator_sha256"] != digest:
            raise ValueError("evaluator checksum mismatch")
        artifacts = raw.get("artifact_sha256")
        log_integrity = _artifact_integrity(path, artifacts, ("evaluator.log",))
        if log_integrity == "checksum_mismatch":
            raise ValueError("evaluator log checksum mismatch")
        trace_integrity = _artifact_integrity(path, artifacts, ("trace.jsonl", "worker.log"))
        status = raw["status"]
        if status in _OUTCOME:
            if not result or result.status != status or raw["evaluator_record_status"] != result.route_status:
                raise ValueError(evaluator_error or "evaluator terminal outcome does not match attempt metadata")
            result_trace_integrity = (trace_integrity if log_integrity == "verified" and artifacts.get("evaluator.log")
                                      else "unverified_metadata")
            if raw.get("recovered_utc"):
                result_trace_integrity = "recovered_without_process_exit"
            return Attempt(path, number, status, result.reason, result, result_trace_integrity)
        if status == "technical_failure":
            if raw.get("failure_stage") == "spawn" and digest is None and raw.get("exit_code") is None:
                return Attempt(path, number, "technical_failure", "process_not_spawned")
            raise ValueError("technical_failure metadata lacks safe spawn-failure evidence")
        if status == "incomplete":
            detail = evaluator_error or (result.reason if result else "evaluator_result_missing")
            return _reviewed_or_incomplete(path, route, seed, mode, number, result, detail)
        raise ValueError("unknown attempt metadata status")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return Attempt(path, number, "invalid", str(exc), result)


def _artifact_integrity(attempt: Path, declared, names: tuple[str, ...]) -> str:
    if declared is None:
        return "unverified_metadata"
    if not isinstance(declared, dict):
        return "checksum_mismatch"
    return "verified" if all(declared.get(name) == _checksum(attempt / name) for name in names) else "checksum_mismatch"


def _checksum(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reviewed_or_incomplete(path: Path, route: Route, seed: int, mode: str, number: int,
                            result: EvaluatorResult | None, detail: str) -> Attempt:
    has_verdict = (path / "technical-verdict.json").is_file()
    if result and result.status in _OUTCOME:
        if has_verdict:
            return Attempt(path, number, "invalid", "verdict_would_override_agent_outcome", result)
        return Attempt(path, number, "incomplete", f"terminal_checkpoint_not_finalized: {detail}", result)
    if not has_verdict:
        return Attempt(path, number, "incomplete", detail, result)
    from .matrix import verify_technical_verdict
    try:
        verify_technical_verdict(path, route.route_id, seed, mode, number)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return Attempt(path, number, "invalid", f"technical verdict invalid: {exc}", result)
    return Attempt(path, number, "technical_failure", "reviewed_infrastructure_failure", result)


def coverage(episodes: list[Episode]) -> dict:
    counts = Counter(episode.status for episode in episodes)
    return {"planned_episodes": len(episodes),
            "terminal_agent_outcomes": sum(counts[status] for status in _OUTCOME),
            **{status: counts[status] for status in ("completed", "agent_failure", "technical_failure",
                                                     "missing", "incomplete", "invalid")},
            "all_attempts": sum(len(e.attempts) for e in episodes),
            "technical_attempts_including_retries": sum(a.status == "technical_failure"
                                                       for e in episodes for a in e.attempts)}
