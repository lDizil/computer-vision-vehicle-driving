"""Score sealed offline hybrid decisions on sampled OpenScene annotations."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from hybrid_drive.assets.files import AtomicFile
from hybrid_drive.experiments.bounded_io import canonical_json, decode_json, read_bounded, require_hex
from hybrid_drive.experiments.frozen_transfer_protocol import SCORE_SCHEMA as TRANSFER_SCORE_SCHEMA
from hybrid_drive.experiments.hybrid_replay import DECISION_SCHEMA, INPUT_SHA256, PREDICTION_SHA256


SCORE_SCHEMA = "mv-offline-hybrid-score-v1"
ORACLE_SHA256 = "dd24e9a2313ad90b756b7717ee493d28353c654137bce3b27c38630f613633ae"
ARM_NAMES = ("fast", "slow_unchecked", "hybrid")
_WINDOW_COUNT = 131
_MAX_BYTES = 4 * 1024**2
_STEPS_S = (.5, 1., 1.5, 2., 2.5)
_UNKNOWN_WINDOWS = {
    "out_of_envelope", "missing_future_samples", "recording_boundary",
    "noncontinuous_future", "future_time_mismatch", "missing_annotations",
    "shared_observed_initial_contact",
}
_CONTACT = "observed_contact"
_NO_CONTACT = "no_observed_contact"
_UNKNOWN = "unknown"
_OUTCOMES = (_CONTACT, _NO_CONTACT, _UNKNOWN)
_STATUSES = ("candidate", "fallback", "failure")


def score_hybrid_replay(decisions: Path, decision_sha: str, oracle: Path, output: Path) -> dict:
    """Read outcome annotations only after the precomputed decisions are verified."""
    require_hex(decision_sha, 64, "hybrid decision seal")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Hybrid score output must be new")
    receipt = _read_sealed(Path(decisions), decision_sha)
    bound = _validated_decisions(receipt, _WINDOW_COUNT)
    label = _read_sealed(Path(oracle), ORACLE_SHA256)
    report = {
        "schema": SCORE_SCHEMA, "decision_sha256": decision_sha, "oracle_sha256": ORACLE_SHA256,
        "prediction_sha256": PREDICTION_SHA256, "input_sha256": INPUT_SHA256, "policy": receipt["policy"],
        "protocol": {
            "scope": "offline_sampled_annotated_contact_only",
            "samples_s": list(_STEPS_S),
            "vulnerable_scope": "annotated_pedestrian_or_bicycle_anchor_centroid_in_camera_frustum",
            "unknown": "incomplete_window_or_choice_without_a_frozen_candidate_annotation",
            "no_observed_contact_is_not_clearance": True,
            "changed": "different_selection_status_or_frozen_candidate_id",
            "filtered_guard_request": "Slow preferred a different candidate, but hybrid did not choose it",
        },
        **_measure(bound, _validated_oracle(label, _WINDOW_COUNT)),
    }
    with AtomicFile(output) as artifact:
        artifact.out.write(canonical_json(report) + b"\n")
        artifact.commit()
    return report


def summarize_hybrid_replay(decisions, oracle, *, expected_windows):
    """Pure measurement of the same contracts, without reading either artifact."""
    if type(expected_windows) is not int or expected_windows < 1:
        raise ValueError("Expected an explicit positive window count")
    return _measure(_validated_decisions(decisions, expected_windows), _validated_oracle(oracle, expected_windows))


def _read_sealed(path, digest):
    raw = read_bounded(path, _MAX_BYTES)
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Hybrid replay artifact does not match its recorded SHA-256")
    return decode_json(raw)


def _receipt_rows(receipt, schema, expected):
    value = _mapping(receipt, "hybrid replay receipt")
    if (value.get("schema") != schema or value.get("prediction_sha256") != PREDICTION_SHA256
            or value.get("input_sha256") != INPUT_SHA256):
        raise ValueError("Expected the pinned prediction and observation cohort")
    rows = _list(value.get("rows"), "cohort rows")
    if len(rows) != expected:
        raise ValueError("Expected the exact cohort window count")
    return rows


def _validated_decisions(receipt, expected):
    rows = _receipt_rows(receipt, DECISION_SCHEMA, expected)
    _mapping(receipt.get("policy"), "offline decision policy")
    indexed, tokens = {}, set()
    for raw in rows:
        row = _mapping(raw, "hybrid decision row")
        key = _unique_identity(row, tokens)
        require_hex(row.get("scene_sha256"), 64, "decision scene")
        require_hex(row.get("plan_hash"), 64, "decision plan")
        ids = _ids(row.get("candidate_ids"), "frozen candidate IDs")
        arms = _mapping(row.get("arms"), "decision arms")
        if set(arms) != set(ARM_NAMES):
            raise ValueError("Expected all three replay arms")
        for name in ARM_NAMES:
            value = _mapping(arms[name], "arm decision")
            status = value.get("status")
            if status not in _STATUSES or "selected_id" not in value:
                raise ValueError("Unknown or incomplete selection status")
            selected = value["selected_id"]
            if selected is not None:
                _member(selected, ids, "selected candidate")
            if (status == "candidate") != (selected is not None):
                raise ValueError("Only a frozen candidate selection may name an ID")
            _identifier(value.get("slow_disposition"), "Slow disposition")
            vetoes = _ids(value.get("applied_veto_ids"), "applied Veto IDs")
            if set(vetoes) - set(ids) or selected in vetoes:
                raise ValueError("Vetoes must name frozen candidates outside the final selection")
        guard = _mapping(row.get("guard"), "Veto guard outcome")
        if "requested_id" not in guard:
            raise ValueError("Expected an explicit guard request ID or null")
        if guard["requested_id"] is not None:
            _member(guard["requested_id"], ids, "guard-requested candidate")
        if guard["requested_id"] != arms["slow_unchecked"]["selected_id"]:
            raise ValueError("Guard preference must match the unchecked Slow choice")
        _identifier(guard.get("reason"), "guard reason")
        indexed[key] = row
    return indexed


def _validated_oracle(receipt, expected):
    indexed, tokens = {}, set()
    for raw in _receipt_rows(receipt, TRANSFER_SCORE_SCHEMA, expected):
        row = _mapping(raw, "oracle row")
        key = _unique_identity(row, tokens)
        status = row.get("window_status")
        if not isinstance(status, str) or (status != "complete" and status not in _UNKNOWN_WINDOWS):
            raise ValueError("Unexpected observed annotation window status")
        count = row.get("candidate_count")
        if type(count) is not int or not 0 <= count <= 8:
            raise ValueError("Invalid oracle candidate count")
        contacts = {}
        if status == "complete":
            candidates = _list(row.get("candidates"), "oracle candidate annotations")
            if not count or len(candidates) != count:
                raise ValueError("Incomplete annotations of a complete window")
            lags = _list(row.get("future_lag_us"), "observed annotation grid")
            if len(lags) != len(_STEPS_S) or any(type(lag) is not int or abs(lag) > 100_000 for lag in lags):
                raise ValueError("Complete window must match all five sampled times")
            for entry in candidates:
                value = _mapping(entry, "sampled candidate annotation")
                candidate = _identifier(value.get("candidate_id"), "oracle candidate ID")
                if candidate in contacts:
                    raise ValueError("Duplicate oracle candidate ID")
                vehicle = _annotation_samples(value.get("vehicle_contact_steps_s"))
                vulnerable = _annotation_samples(value.get("vulnerable_contact_steps_s"))
                contacts[candidate] = {
                    "outcome": _CONTACT if vehicle or vulnerable else _NO_CONTACT,
                    "vehicle_contact_steps_s": vehicle, "vulnerable_contact_steps_s": vulnerable,
                }
        elif "candidates" in row:
            raise ValueError("Incomplete windows cannot contain full per-candidate outcomes")
        indexed[key] = row, contacts
    return indexed


def _annotation_samples(value):
    samples = _list(value, "contact sample times")
    if any(type(x) not in (int, float) or x not in _STEPS_S for x in samples) or samples != sorted(set(samples)):
        raise ValueError("Contact times must be unique ordered samples on the frozen grid")
    return samples


def _unique_identity(row, tokens):
    token, digest = row.get("sample_token"), row.get("snapshot_sha256")
    require_hex(token, 16, "sample token")
    require_hex(digest, 64, "camera snapshot digest")
    _identifier(row.get("recording"), "recording")
    stamp = row.get("ref_time_us")
    if type(stamp) is not int or stamp < 0:
        raise ValueError("Expected an integer reference time")
    if token in tokens:
        raise ValueError("Duplicate sample token")
    tokens.add(token)
    return token, digest


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _list(value, name):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _ids(value, name):
    items = _list(value, name)
    ids = [_identifier(x, name) for x in items]
    if len(ids) > 8 or len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate or excessive {name}")
    return ids


def _member(value, ids, name):
    if _identifier(value, name) not in ids:
        raise ValueError(f"{name} must come from the exact frozen candidate IDs")


def _measure(decisions, oracle):
    if decisions.keys() != oracle.keys():
        raise ValueError("Decisions and oracle must cover the exact same captured identities")
    rows = []
    for key, decision in decisions.items():
        reference, contacts = oracle[key]
        ids = decision["candidate_ids"]
        if (decision["recording"], decision["ref_time_us"]) != (reference["recording"], reference["ref_time_us"]):
            raise ValueError("Mismatched recording or reference time for a captured snapshot")
        complete_roster_changed = reference["window_status"] == "complete" and set(contacts) != set(ids)
        if reference["candidate_count"] != len(ids) or complete_roster_changed:
            raise ValueError("Mismatched frozen candidate roster")
        rows.append(_score_row(decision, reference["window_status"], contacts))
    return {"summary": _summarize(rows), "rows": rows}


def _score_row(decision, status, contacts):
    ids = decision["candidate_ids"]
    by_id = {key: contacts.get(key, {"outcome": _UNKNOWN}) for key in ids}
    arms = {}
    for name in ARM_NAMES:
        pick = decision["arms"][name]
        selected = pick["selected_id"]
        vetoes = [
            {"candidate_id": key, "outcome": by_id[key]["outcome"]}
            for key in ids if key in pick["applied_veto_ids"]
        ]
        arms[name] = {
            "selected_id": selected, "status": pick["status"], "slow_disposition": pick["slow_disposition"],
            "outcome": by_id[selected]["outcome"] if selected is not None else _UNKNOWN,
            "applied_vetoes": vetoes,
        }
    requested = decision["guard"]["requested_id"]
    requested_switch = requested is not None and requested != arms["fast"]["selected_id"]
    guard = {
        "requested_id": requested, "requested_switch": requested_switch,
        "reason": decision["guard"]["reason"],
        "filtered": requested_switch and requested != arms["hybrid"]["selected_id"],
        "requested_outcome": by_id[requested]["outcome"] if requested_switch else None,
    }
    return {
        **{key: decision[key] for key in ("sample_token", "snapshot_sha256", "recording",
                                         "ref_time_us", "scene_sha256", "plan_hash", "candidate_ids")},
        "window_status": status, "candidates": [{"candidate_id": key, **by_id[key]} for key in ids],
        "arms": arms, "guard": guard,
    }


def _summarize(rows):
    arms = {}
    for name in ARM_NAMES:
        picks = [row["arms"][name] for row in rows]
        arms[name] = {
            "outcomes": _counts((pick["outcome"] for pick in picks), _OUTCOMES),
            "selection_statuses": _counts((pick["status"] for pick in picks), _STATUSES),
            "slow_dispositions": dict(Counter(pick["slow_disposition"] for pick in picks)),
            "applied_veto_windows": sum(bool(pick["applied_vetoes"]) for pick in picks),
            "applied_vetoes": _counts((veto["outcome"] for pick in picks for veto in pick["applied_vetoes"]), _OUTCOMES),
        }
    requested = [row["guard"] for row in rows if row["guard"]["requested_switch"]]
    filtered = [row for row in requested if row["filtered"]]
    return {
        "windows": len(rows), "complete_windows": sum(row["window_status"] == "complete" for row in rows),
        "window_statuses": dict(Counter(row["window_status"] for row in rows)),
        "arms": arms, "paired_vs_fast": {arm: _paired(rows, arm) for arm in ARM_NAMES[1:]},
        "guard": {
            "requested": len(requested), "filtered": len(filtered),
            "requested_outcomes": _counts((row["requested_outcome"] for row in requested), _OUTCOMES),
            "filtered_outcomes": _counts((row["requested_outcome"] for row in filtered), _OUTCOMES),
            "filtered_by_reason": dict(Counter(row["reason"] for row in filtered)),
        },
    }


def _paired(rows, arm):
    counts = Counter(changed=0, unchanged=0, changed_with_unknown=0, rescued=0, worsened=0,
                     both_no_observed_contact=0, both_observed_contact=0, unknown=0)
    for row in rows:
        baseline, proposed = row["arms"]["fast"], row["arms"][arm]
        changed = (baseline["status"], baseline["selected_id"]) != (proposed["status"], proposed["selected_id"])
        counts["changed" if changed else "unchanged"] += 1
        before, after = baseline["outcome"], proposed["outcome"]
        if _UNKNOWN in (before, after):
            counts["unknown"] += 1
            counts["changed_with_unknown"] += int(changed)
        elif before == after:
            counts[f"both_{before}"] += 1
        else:
            counts["rescued" if before == _CONTACT else "worsened"] += 1
    return dict(counts)


def _counts(values, keys):
    counts = Counter(values)
    return {key: counts[key] for key in keys}
