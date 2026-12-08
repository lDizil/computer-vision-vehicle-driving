"""Read one official Bench2Drive 0.0.4 SENSORS episode, without CARLA."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


COLLISION_FIELDS = ("collisions_layout", "collisions_pedestrian", "collisions_vehicle")
COMPLETE = {"Completed", "Perfect"}
AGENT_FAILURES = {"Failed", "Failed - Agent timed out", "Failed - Agent deviated from the route",
                  "Failed - Agent got blocked", "Failed - Agent crashed", "Failed - TickRuntime",
                  "Failed - Agent's sensors were invalid", "Failed - Agent couldn't be set up"}
_WATCHDOG = re.compile(r"^RuntimeError: Agent took longer than \d+(?:\.\d+)?s to send its command\s*$")


@dataclass(frozen=True)
class EvaluatorResult:
    status: str
    reason: str
    route_status: str
    entry_status: str
    driving_score: float
    progress_pct: float
    infractions: dict[str, list[str]]

    @property
    def contacted(self) -> bool:
        return any(self.infractions[key] for key in COLLISION_FIELDS)

    @property
    def success(self) -> bool:
        return self.status == "completed" and not self.contacted


def read_evaluator(path: Path, route_id: str, town: str | None = None) -> EvaluatorResult:
    """Require a terminal record for exactly this route and repetition 0."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entry_status = raw["entry_status"]
        checkpoint = raw["_checkpoint"]
        records, progress = checkpoint["records"], checkpoint["progress"]
        if not (isinstance(records, list) and len(records) == 1 and progress == [1, 1]
                and all(type(value) is int for value in progress)):
            raise ValueError("expected one terminal evaluator record and progress [1, 1]")
        record = records[0]
        if record["route_id"] != f"RouteScenario_{route_id}_rep0" or type(record["index"]) is not int or record["index"] != 0:
            raise ValueError("evaluator route or repetition mismatch")
        if town is not None and record["town_name"] != town:
            raise ValueError("evaluator town mismatch")
        route_status = record["status"]
        if not isinstance(route_status, str) or not route_status:
            raise ValueError("invalid evaluator route status")
        if entry_status not in {"Finished", "Started", "Crashed", "Rejected", "Invalid"}:
            raise ValueError("invalid evaluator entry status")
        score = _score(record["scores"]["score_composed"], "score_composed")
        progress_pct = _score(record["scores"]["score_route"], "score_route")
        if score > progress_pct + 1e-6:
            raise ValueError("driving score exceeds route progress")
        infractions = record["infractions"]
        if (not isinstance(infractions, dict) or not set((*COLLISION_FIELDS, "route_timeout")) <= infractions.keys()
                or any(not isinstance(value, list) or not all(isinstance(item, str) for item in value)
                       for value in infractions.values())):
            raise ValueError("missing or malformed evaluator infraction lists")
        contacted = any(infractions[key] for key in COLLISION_FIELDS)
        agent_watchdog_timeout = (route_status == "Failed - Simulation crashed"
                                  and logged_agent_deadline(path.with_name("evaluator.log")))
        status, reason = _classification(entry_status, route_status, progress_pct, infractions, contacted, agent_watchdog_timeout)
    except (OSError, KeyError, TypeError, ValueError, UnicodeError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    return EvaluatorResult(status, reason, route_status, entry_status, score, progress_pct, infractions)


def logged_agent_deadline(log: Path) -> bool:
    if not log.is_file():
        return False
    with log.open(encoding="utf-8", errors="replace") as stream:
        # A regex for the exact upstream exception distinguishes the agent's
        # watchdog from the simulator's separate update watchdog.
        return any(_WATCHDOG.fullmatch(line.replace("\x1b[0m", "").strip()) for line in stream)


def _classification(entry_status: str, route_status: str, progress_pct: float,
                    infractions: dict[str, list[str]], contacted: bool,
                    agent_watchdog_timeout: bool) -> tuple[str, str]:
    if route_status in COMPLETE and entry_status == "Finished" and progress_pct == 100:
        if route_status == "Perfect" and any(infractions.values()):
            raise ValueError("Perfect route cannot have recorded infractions")
        if not infractions["route_timeout"] and not infractions.get("vehicle_blocked"):
            return "completed", route_status
    if contacted:
        return "agent_failure", f"contact retained: {route_status} ({entry_status})"
    if infractions["route_timeout"] or infractions.get("vehicle_blocked") or infractions.get("route_dev"):
        return "agent_failure", route_status
    if route_status == "Failed - Simulation crashed" and agent_watchdog_timeout:
        return "agent_failure", "agent callback watchdog timeout (evaluator logged Simulation crashed)"
    if "Simulation crashed" in route_status or entry_status == "Crashed":
        return "needs_technical_review", route_status
    if route_status in AGENT_FAILURES:
        return "agent_failure", route_status
    return "incomplete", f"{route_status} ({entry_status})"


def _score(value: float, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 100 or not math.isfinite(value):
        raise ValueError(f"invalid evaluator {name}")
    return float(value)
