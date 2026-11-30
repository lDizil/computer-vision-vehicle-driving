from copy import deepcopy
from hashlib import sha256
import json

import pytest

from hybrid_drive.experiments import hybrid_replay_score as score


def _choice(selected, *, status="candidate", veto=(), disposition="not_requested"):
    return {
        "selected_id": selected, "status": status, "applied_veto_ids": list(veto),
        "slow_disposition": disposition,
    }


def _decision(n, fast="left", unchecked="right", hybrid="right"):
    return {
        "sample_token": f"{n:016x}", "recording": "test", "ref_time_us": 1_000_000 + n,
        "snapshot_sha256": f"{n:064x}", "scene_sha256": "a" * 64, "plan_hash": "f" * 64,
        "candidate_ids": ["left", "right"],
        "arms": {"fast": _choice(fast), "slow_unchecked": _choice(unchecked), "hybrid": _choice(hybrid)},
        "guard": {"requested_id": unchecked, "reason": "relative_preference"},
    }


def _annotation(row, *, vehicle=None, vulnerable=None, status="complete"):
    output = {key: row[key] for key in ("sample_token", "recording", "ref_time_us", "snapshot_sha256")}
    output.update(window_status=status, candidate_count=len(row["candidate_ids"]))
    if status == "complete":
        output["future_lag_us"] = [0] * 5
        output["candidates"] = [{
            "candidate_id": key, "vehicle_contact_steps_s": [1.] if key == vehicle else [],
            "vulnerable_contact_steps_s": [2.] if key == vulnerable else [],
        } for key in reversed(row["candidate_ids"])]
    return output


def _receipts(decisions, annotations):
    shared = {"prediction_sha256": score.PREDICTION_SHA256, "input_sha256": score.INPUT_SHA256}
    return (
        {"schema": score.DECISION_SCHEMA, "policy": {"fixture": True}, "rows": decisions, **shared},
        {"schema": score.TRANSFER_SCORE_SCHEMA, "rows": annotations, **shared},
    )


def test_pairing_distinguishes_rescue_regression_filter_and_selection_unknown():
    rescue, protect, unknown, fallback = (_decision(n) for n in range(1, 5))
    rescue["guard"] = {"requested_id": "right", "reason": "relative_mask_applied"}
    rescue["arms"]["hybrid"] = _choice("right", veto=["left"], disposition="applied")
    protect["guard"] = {"requested_id": "right", "reason": "earlier_fast_forecast_contact"}
    protect["arms"]["slow_unchecked"] = _choice("right", veto=["left"], disposition="applied")
    protect["arms"]["hybrid"] = _choice("left")
    unknown["guard"] = {"requested_id": "right", "reason": "insufficient_fast_geometry"}
    unknown["arms"]["hybrid"] = _choice(None, status="fallback")
    fallback["arms"]["hybrid"] = _choice(None, status="failure", veto=["right", "left"], disposition="applied")
    fallback["arms"]["slow_unchecked"] = _choice(None, status="failure")
    fallback["guard"] = {"requested_id": None, "reason": "no_competing_admissible_candidate"}
    rows = [rescue, protect, unknown, fallback]
    annot = [_annotation(rescue, vehicle="left"), _annotation(protect, vulnerable="right"),
             _annotation(unknown, status="missing_future_samples"), _annotation(fallback, vulnerable="left")]
    result = score.summarize_hybrid_replay(*_receipts(rows, annot[::-1]), expected_windows=4)
    summary = result["summary"]
    assert summary["windows"] == 4
    assert summary["complete_windows"] == 3
    assert summary["arms"]["hybrid"]["outcomes"] == {
        "observed_contact": 0, "no_observed_contact": 2, "unknown": 2,
    }
    assert summary["arms"]["hybrid"]["selection_statuses"] == {"candidate": 2, "fallback": 1, "failure": 1}
    assert summary["arms"]["hybrid"]["applied_vetoes"] == {
        "observed_contact": 2, "no_observed_contact": 1, "unknown": 0,
    }
    assert summary["paired_vs_fast"]["hybrid"] == {
        "changed": 3, "unchanged": 1, "changed_with_unknown": 2, "rescued": 1, "worsened": 0,
        "both_no_observed_contact": 1, "both_observed_contact": 0, "unknown": 2,
    }
    assert summary["paired_vs_fast"]["slow_unchecked"]["worsened"] == 1
    assert summary["guard"]["requested"] == 3 and summary["guard"]["filtered"] == 2
    assert summary["guard"]["filtered_outcomes"] == {
        "observed_contact": 1, "no_observed_contact": 0, "unknown": 1,
    }
    assert result["rows"][0]["arms"]["hybrid"]["selected_id"] == "right"
    assert [v["candidate_id"] for v in result["rows"][3]["arms"]["hybrid"]["applied_vetoes"]] == ["left", "right"]
    assert result["rows"][1]["candidates"][1]["vulnerable_contact_steps_s"] == [2.]


def test_agreement_and_successful_override_are_not_filtered():
    agree = _decision(1, unchecked="left", hybrid="left")
    override = _decision(2)
    override["arms"]["hybrid"] = _choice("right", veto=["left"], disposition="applied")
    result = score.summarize_hybrid_replay(
        *_receipts([agree, override], [_annotation(agree), _annotation(override)]),
        expected_windows=2,
    )
    assert result["summary"]["guard"]["requested"] == 1
    assert result["summary"]["guard"]["filtered"] == 0
    assert not result["rows"][0]["guard"]["requested_switch"]
    assert not result["rows"][1]["guard"]["filtered"]


@pytest.mark.parametrize("side", ("decisions", "oracle"))
def test_duplicate_token_is_rejected_even_with_different_snapshot_sha(side):
    rows = [_decision(1), _decision(2)]
    annot = [_annotation(row) for row in rows]
    bad = rows if side == "decisions" else annot
    bad[1]["sample_token"] = bad[0]["sample_token"]
    with pytest.raises(ValueError, match="Duplicate sample token"):
        score.summarize_hybrid_replay(*_receipts(rows, annot), expected_windows=2)


@pytest.mark.parametrize(("field", "bad", "match"), (
    ("snapshot_sha256", "e" * 64, "same captured identities"),
    ("recording", "different", "Mismatched recording"),
    ("ref_time_us", 0, "reference time"),
    ("candidate_count", 1, "Incomplete annotations"),
    ("future_lag_us", [0, 0, 0, 0, 100_001], "five sampled times"),
))
def test_bound_annotation_identity_and_time_grid_are_enforced(field, bad, match):
    row = _decision(1)
    annot = _annotation(row)
    annot[field] = bad
    with pytest.raises(ValueError, match=match):
        score.summarize_hybrid_replay(*_receipts([row], [annot]), expected_windows=1)


def test_exact_candidate_roster_and_sampled_contact_grid():
    row = _decision(1)
    annot = _annotation(row)
    changed = deepcopy(annot)
    changed["candidates"][0]["candidate_id"] = "absent"
    with pytest.raises(ValueError, match="candidate roster"):
        score.summarize_hybrid_replay(*_receipts([row], [changed]), expected_windows=1)
    annot["candidates"][0]["vehicle_contact_steps_s"] = [3.]
    with pytest.raises(ValueError, match="frozen grid"):
        score.summarize_hybrid_replay(*_receipts([row], [annot]), expected_windows=1)


def test_incomplete_oracle_cannot_impute_contact_or_omit_candidate_count():
    row = _decision(1)
    row["arms"]["hybrid"] = _choice("right", veto=["left"], disposition="applied")
    annot = _annotation(row, status="noncontinuous_future")
    result = score.summarize_hybrid_replay(*_receipts([row], [annot]), expected_windows=1)
    assert result["summary"]["arms"]["hybrid"]["applied_vetoes"]["unknown"] == 1
    assert result["summary"]["paired_vs_fast"]["hybrid"]["rescued"] == 0
    annot["candidate_count"] = 1
    with pytest.raises(ValueError, match="candidate roster"):
        score.summarize_hybrid_replay(*_receipts([row], [annot]), expected_windows=1)


def test_malformed_decision_does_not_open_oracle(tmp_path):
    root = tmp_path.resolve()
    row = _decision(1)
    row["arms"]["hybrid"]["applied_veto_ids"] = ["right"]
    body, _ = _receipts([row], [])
    path = root / "decisions.json"
    data = json.dumps(body).encode()
    path.write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256"):
        score.score_hybrid_replay(path, "0" * 64, root / "missing.json", root / "report.json")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(score, "_WINDOW_COUNT", 1)
        with pytest.raises(ValueError, match="outside the final selection"):
            score.score_hybrid_replay(path, sha256(data).hexdigest(), root / "missing.json", root / "report.json")


def test_file_stage_checks_oracle_digest_and_never_replaces_existing_output(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    row = _decision(1)
    decisions, oracle = _receipts([row], [_annotation(row, vehicle="left")])
    decision_path, oracle_path, output = (root / name for name in ("decisions.json", "oracle.json", "score.json"))
    decision_bytes, oracle_bytes = json.dumps(decisions).encode(), json.dumps(oracle).encode()
    decision_path.write_bytes(decision_bytes)
    oracle_path.write_bytes(oracle_bytes)
    pin = sha256(decision_bytes).hexdigest()
    monkeypatch.setattr(score, "_WINDOW_COUNT", 1)
    with pytest.raises(ValueError, match="SHA-256"):
        score.score_hybrid_replay(decision_path, pin, oracle_path, output)
    assert not output.exists()
    monkeypatch.setattr(score, "ORACLE_SHA256", sha256(oracle_bytes).hexdigest())
    result = score.score_hybrid_replay(decision_path, pin, oracle_path, output)
    assert json.loads(output.read_bytes()) == result
    assert result["decision_sha256"] == pin
    assert result["summary"]["arms"]["fast"]["outcomes"]["observed_contact"] == 1
    oracle_path.unlink()
    with pytest.raises(ValueError, match="must be new"):
        score.score_hybrid_replay(decision_path, pin, oracle_path, output)
    assert json.loads(output.read_bytes()) == result
