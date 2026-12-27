"""Compare evaluator-returned controls on the common causal prefix of two routes."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from struct import pack, unpack


_FRAME_MARKER = "MV_FRAME_TRACE "
_SHA = re.compile(r"[0-9a-f]{64}")
_COMMAND_KINDS = {"new_plan", "held", "protective", "none"}


@dataclass(frozen=True)
class WorkerFrame:
    candidates: str | None
    fast_choice: str | None
    selected: str | None
    study_mode: str | None
    worker_status: str | None
    control: tuple[float, ...] | None
    fallback_control: tuple[float, ...] | None
    trigger: str | None
    slow_disposition: str | None
    veto: str | None
    proposed: str | None
    proposal_observed: bool
    predicted_contact_s: float | None
    occluded_cells: int | None
    corridor_cells: int | None
    corridor_version: str | None = None
    occlusion_threshold: float | None = None
    trigger_profile: str | None = None
    visibility_repeat_us: int | None = None
    brake_memory_us: int | None = None
    visibility_rise_pp: int | None = None
    trigger_reason: str | None = None
    overlap_repeat_us: int | None = None
    next_entry_s: float | None = None


@dataclass(frozen=True)
class Frame:
    frame: int
    time_s: float
    observation: str | None
    wire: str | None
    kind: str
    control: tuple[float, ...] | None
    transport_status: str | None
    worker: WorkerFrame | None


@dataclass(frozen=True)
class RouteTrace:
    status: str
    frames: tuple[Frame, ...] = ()

    def counts(self) -> dict:
        if self.status != "valid_callback_trace":
            return {}
        frames = self.frames
        planned = [frame for frame in frames if frame.kind == "new_plan"]
        classified = [frame for frame in planned if frame.worker and frame.worker.fast_choice is not None
                      and frame.worker.selected is not None and _worker_command_returned(frame) is True]
        study = [frame.worker for frame in frames if frame.worker and frame.worker.study_mode in {"A", "B", "C", "D"}]
        launches = [worker for worker in study if worker.trigger == "launched"]
        nominations = [worker for worker in launches if worker.veto is not None and worker.proposed is not None]
        slow_suggestions = [frame for frame in planned if frame.worker and frame.worker.study_mode in {"C", "D"}
                            and frame.worker.trigger == "launched" and frame.worker.slow_disposition == "applied"]
        confirmed = sum(frame.worker.fallback_control is not None and
                        _worker_command_returned(frame) is True for frame in slow_suggestions)
        ambiguous = sum(frame.worker.fallback_control is None or
                        _worker_command_returned(frame) is None for frame in slow_suggestions)
        unchanged = sum(frame.worker.fallback_control is not None and frame.worker.control is not None
                        and _carla_control(frame.worker.control) == _carla_control(frame.worker.fallback_control)
                        and _carla_control(frame.control) == _carla_control(frame.worker.control)
                        for frame in slow_suggestions)
        return {
            "callback_frames": len(frames),
            "wire_callback_frames": sum(frame.wire is not None for frame in frames),
            "new_plan_ticks": len(planned),
            "held_ticks": sum(frame.kind == "held" for frame in frames),
            "protective_ticks": sum(frame.kind == "protective" for frame in frames),
            "protective_brake_bouts": sum(frame.kind == "protective" and
                                          (index == 0 or frames[index - 1].kind != "protective")
                                          for index, frame in enumerate(frames)),
            "new_plan_ticks_with_choice": len(classified),
            "new_plan_ticks_different_from_fast": sum(frame.worker.selected != frame.worker.fast_choice
                                                       for frame in classified),
            "transport_error_ticks": sum(frame.transport_status is not None for frame in frames),
            "worker_joined_ticks": len(study),
            "slow_launch_ticks": len(launches) if study else None,
            "slow_busy_ticks": sum(worker.trigger == "busy" for worker in study) if study else None,
            "slow_overlap_cooldown_ticks": sum(worker.trigger == "overlap_cooldown" for worker in study) if study else None,
            "slow_visibility_cooldown_ticks": sum(worker.trigger == "visibility_cooldown" for worker in study) if study else None,
            "slow_wait_or_reply_expired_ticks": sum(worker.worker_status in {"slow_wait_expired", "slow_reply_expired"}
                                                    for worker in launches) if study else None,
            "slow_intervention_returned_ticks": confirmed if study else None,
            "slow_same_control_ticks": unchanged if study else None,
            "slow_callbacks_ambiguous_fallback": ambiguous if study else None,
            "slow_launches_without_confirmed_intervention": len(launches) - confirmed if study else None,
            "veto_geometry_nominations": len(nominations) if study else None,
            "veto_rejected_ticks": sum(worker.veto != "applied" for worker in nominations) if study else None,
        }


def read_trace(attempt_dir: Path) -> RouteTrace:
    path = attempt_dir / "trace.jsonl"
    if not path.is_file():
        return RouteTrace("trace_missing")
    try:
        worker = _read_worker(attempt_dir / "worker.log")
        with path.open(encoding="utf-8") as stream:
            frames = tuple(_frame(json.loads(line), worker) for line in stream)
        if not frames:
            return RouteTrace("trace_empty")
        if any(b.frame != a.frame + 1 or b.time_s <= a.time_s for a, b in zip(frames, frames[1:])):
            return RouteTrace("trace_frame_gap_or_clock_regression")
    except (OSError, KeyError, TypeError, ValueError):
        return RouteTrace("trace_malformed")
    return RouteTrace("valid_callback_trace", frames)


def compare_traces(base: RouteTrace, alt: RouteTrace, *, compare_slow: bool = False) -> dict:
    """Stop comparison at the first differing callback command, including that input."""
    out = {"prefix_status": "trace_unavailable", "callback_commands_differ": None,
           "first_differing_relative_tick": None, "compared_ticks": 0, "matched_fast_ticks": 0,
           "compared_slow_trigger_ticks": 0, "compared_slow_proposals": 0, "unmatched_slow_proposals": 0}
    if base.status != "valid_callback_trace" or alt.status != "valid_callback_trace":
        return out
    clocks = (base.frames[0].time_s, alt.frames[0].time_s)
    errors = set()
    for offset, (a, b) in enumerate(zip(base.frames, alt.frames)):
        out["compared_ticks"] += 1
        # CARLA's 0.05 s tick is float32. Tolerate modest roundoff, not a shifted tick.
        if not math.isclose(a.time_s - clocks[0], b.time_s - clocks[1], rel_tol=0.0, abs_tol=0.002):
            errors.add("relative_clock_mismatch")
        if a.observation is None or b.observation is None:
            errors.add("observation_hash_unavailable")
        elif a.observation != b.observation:
            errors.add("observations_differ")
        a_fast = (a.worker.candidates, a.worker.fast_choice) if a.worker else (None, None)
        b_fast = (b.worker.candidates, b.worker.fast_choice) if b.worker else (None, None)
        if all(a_fast) and all(b_fast):
            if a_fast != b_fast:
                errors.add("fast_bank_or_initial_choice_differs")
            else:
                out["matched_fast_ticks"] += 1
        elif any(a_fast) or any(b_fast) or a.kind == "new_plan" or b.kind == "new_plan":
            errors.add("fast_bank_or_initial_choice_unavailable")
        elif a.wire or b.wire:
            if not (a.worker and b.worker):
                errors.add("wire_worker_join_missing")
            elif a.worker.worker_status != b.worker.worker_status:
                errors.add("fast_preplan_status_differs")
        amissing = a.control is None or b.control is None
        diverging = not amissing and _carla_control(a.control) != _carla_control(b.control)
        if compare_slow and (all(a_fast) or all(b_fast)):
            a_worker, b_worker = a.worker, b.worker
            if not (a_worker and b_worker and a_worker.study_mode == "C" and b_worker.study_mode == "D"):
                errors.add("slow_mode_trace_unavailable")
            else:
                _compare_slow(a_worker, b_worker, out, errors, diverging=diverging)
        if amissing:
            errors.add("callback_command_missing")
            break
        if diverging:
            out["callback_commands_differ"] = True
            out["first_differing_relative_tick"] = offset
            break
    else:
        if len(base.frames) == len(alt.frames):
            out["callback_commands_differ"] = False
        else:
            errors.add("no_divergence_before_shorter_trace_ended")
    if not out["matched_fast_ticks"]:
        errors.add("no_matched_fast_tick")
    out["prefix_status"] = ";".join(sorted(errors)) if errors else "verified"
    return out


def _carla_control(control: tuple[float, ...]) -> tuple[float, ...]:
    # CARLA 0.9.15 stores VehicleControl's three numeric channels as C++ float.
    return unpack(">3f", pack(">3f", *control))


def _compare_slow(a: WorkerFrame, b: WorkerFrame, counters: dict, errors: set[str], *, diverging: bool) -> None:
    counters["compared_slow_trigger_ticks"] += 1
    if ((a.corridor_version, a.occlusion_threshold, a.trigger_profile, a.visibility_repeat_us,
         a.brake_memory_us, a.visibility_rise_pp, a.overlap_repeat_us) !=
            (b.corridor_version, b.occlusion_threshold, b.trigger_profile, b.visibility_repeat_us,
             b.brake_memory_us, b.visibility_rise_pp, b.overlap_repeat_us)):
        errors.add("slow_trigger_protocol_differs")
    if ((a.predicted_contact_s, a.next_entry_s, a.occluded_cells, a.corridor_cells) !=
            (b.predicted_contact_s, b.next_entry_s, b.occluded_cells, b.corridor_cells)):
        errors.add("slow_trigger_evidence_differs")
    if a.trigger != b.trigger or a.trigger_reason != b.trigger_reason:
        errors.add("slow_trigger_disposition_differs")
    if a.proposal_observed and b.proposal_observed:
        counters["compared_slow_proposals"] += 1
        if a.proposed != b.proposed:
            errors.add("slow_nominations_differ")
    elif a.proposal_observed != b.proposal_observed:
        counters["unmatched_slow_proposals"] += 1
        errors.add("slow_nomination_unavailable_in_one_arm")
    elif diverging and a.trigger == "launched" and b.trigger == "launched":
        errors.add("commands_differ_before_observed_slow_nomination")


def _read_worker(path: Path) -> dict[tuple[int, str], WorkerFrame]:
    result = {}
    if not path.is_file():
        return result
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.startswith(_FRAME_MARKER):
                continue
            raw = json.loads(line[len(_FRAME_MARKER):])
            frame = raw["frame"]
            source = _sha(raw["source_sha256"])
            if type(frame) is not int or frame < 0 or source is None or (frame, source) in result:
                raise ValueError("bad or duplicate worker trace key")
            lease = raw.get("lease") or {}
            fallback = _control(raw.get("fast_fallback_control"), worker_order=True)
            leased = _control(lease.get("control"), worker_order=True)
            if fallback is not None and leased is not None and _carla_control(fallback) != _carla_control(leased):
                raise ValueError("fallback and lease do not agree")
            result[frame, source] = WorkerFrame(
                _sha(raw.get("fast_candidates_sha256")),
                _maybe_id(raw.get("fast_choice_id")),
                _maybe_id(raw.get("selected_id")),
                _maybe_id(raw.get("study_mode")),
                _maybe_id(raw.get("worker_status")),
                _control(raw.get("control"), worker_order=True),
                fallback if fallback is not None else leased,
                _maybe_id(raw.get("trigger")),
                _maybe_id(raw.get("slow_disposition")),
                _maybe_id(raw.get("safety_veto")),
                _maybe_id(raw.get("slow_proposed_id")),
                "slow_proposed_id" in raw,
                _maybe_nonnegative(raw.get("fast_contact_time_s")),
                _maybe_nonnegative(raw.get("occluded_cells")),
                _maybe_nonnegative(raw.get("corridor_cells")),
                _maybe_id(raw.get("corridor_version")),
                _maybe_nonnegative(raw.get("occlusion_threshold")),
                _maybe_id(raw.get("trigger_profile")),
                _maybe_nonnegative(raw.get("visibility_repeat_us")),
                _maybe_nonnegative(raw.get("brake_memory_us")),
                _maybe_nonnegative(raw.get("visibility_rise_pp")),
                _maybe_id(raw.get("trigger_reason")),
                _maybe_nonnegative(raw.get("overlap_repeat_us")),
                _maybe_nonnegative(raw.get("next_entry_s")),
            )
    return result


def _frame(raw, worker: dict[tuple[int, str], WorkerFrame]) -> Frame:
    frame = raw["frame_id"]
    time_s = raw["sim_time_s"]
    if type(frame) is not int or frame < 0 or not _finite(time_s) or time_s < 0:
        raise ValueError("malformed frame counter or simulator time")
    command = raw["command"]
    control = _control(command["values"])
    kind = command["kind"]
    if kind not in _COMMAND_KINDS or (kind == "none") != (control is None):
        raise ValueError("invalid callback command")
    wire = _sha(raw.get("wire_sha256"))
    return Frame(frame, time_s, _sha(raw.get("observation_sha256")), wire, kind,
                 control, _maybe_id(raw.get("transport_status")), worker.get((frame, wire)))


def _worker_command_returned(frame: Frame) -> bool | None:
    worker = frame.worker
    if worker is None or worker.control is None or frame.control is None:
        return None
    command = _carla_control(worker.control)
    if (worker.slow_disposition == 'applied' and worker.fallback_control is not None
            and _carla_control(worker.fallback_control) == command):
        return None  # A lease and its fallback would send the same CARLA control.
    return _carla_control(frame.control) == command


def _control(value, *, worker_order=False) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 3 or not all(_finite(item) for item in value):
        raise ValueError("invalid control triplet")
    throttle, brake, steer = (value[1], value[2], value[0]) if worker_order else value
    if not (0 <= throttle <= 1 and 0 <= brake <= 1 and -1 <= steer <= 1):
        raise ValueError("invalid control value")
    return throttle, brake, steer


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sha(value) -> str | None:
    if value is not None and (not isinstance(value, str) or not _SHA.fullmatch(value)):
        raise ValueError("invalid SHA-256 digest")
    return value


def _maybe_id(value) -> str | None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError("invalid candidate ID")
    return value


def _maybe_nonnegative(value):
    if value is not None and (not _finite(value) or value < 0):
        raise ValueError("negative or nonfinite trigger evidence")
    return value
