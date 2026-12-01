from copy import deepcopy
import hashlib
import json

import pytest

from hybrid_drive.experiments import vru_clip_training_score as score


def _recording(day):
    return f"2024.01.{day:02d}.12.00.00_veh-1"


def _clip(i, day=1, actor=None, kind="person", x=10.):
    token = f"{i:016x}"
    recording = _recording(day)
    primary = f"{i + 1000:016x}" if actor is None else actor
    return {"sample_token": token, "recording": recording, "primary_id": primary, "frames": {
        phase: [{"track_id": primary, "kind": kind, "xy_m": [x, 0.]},
                {"track_id": "other_track", "kind": kind, "xy_m": [x + 8., 0.]}]
        for phase in score.LOOKBACK
    }}


def _prediction(label, *, link=False, wrong=False):
    old, prev, cur = "older_object", "previous_object", "current_object"
    frames = {}
    for phase, ident in zip(score.LOOKBACK, (old, prev, cur), strict=True):
        obj = label["frames"][phase][int(phase == "previous" and wrong)]
        frames[phase] = [{"object_id": ident, "kind": obj["kind"], "xy_m": obj["xy_m"],
                         "previous_object_id": prev if phase == "current" and link else None}]
    return {"sample_token": label["sample_token"], "recording": label["recording"], "frames": frames}


def _arms(baseline, lineage=None, depth=None):
    return {score.BASELINE: baseline, "lineage_only": baseline if lineage is None else lineage,
            "depth_and_lineage": baseline if depth is None else depth}


def _envelope(arms, **changes):
    return {"schema": score.SCHEMA, "labels_read": False,
            "source_hashes": [s.input_sha256 for s in score.SOURCES], "arms": arms, **changes}


def _labels_and_maps():
    labels = [_clip(i, day=1 + i % 5, kind="bicycle" if i == 8 else "person", x=20. if i >= 6 else 10.)
              for i in range(1, 9)]
    groups = {c["sample_token"]: score._group(c["recording"]) for c in labels}
    expanded = {c["sample_token"] for c in labels[1:]}
    return labels, groups, expanded


def test_prediction_header_rejects_dataset_change_or_targets_mounted():
    arms = _arms([])
    with pytest.raises(ValueError, match="input-only"):
        score._check_header({**_envelope(arms), "labels_read": 0})
    with pytest.raises(ValueError, match="input-only"):
        score._check_header({**_envelope(arms), "source_hashes": list(reversed([s.input_sha256 for s in score.SOURCES]))})
    with pytest.raises(ValueError, match="both"):
        score._check_header(_envelope({score.BASELINE: []}))


def test_require_every_window_in_order_and_valid_link():
    labels = [_clip(1), _clip(2)]
    windows = [_prediction(c) for c in labels]
    with pytest.raises(ValueError, match="every fixed"):
        score._check_rosters(_arms(windows, lineage=windows[:1]), labels)
    with pytest.raises(ValueError, match="order"):
        score._check_rosters(_arms(windows, depth=windows[::-1]), labels)
    wrong = deepcopy(windows)
    wrong[0]["frames"]["previous"][0]["previous_object_id"] = "nonexistent"
    with pytest.raises(ValueError, match="adjacent earlier frame"):
        score._check_rosters(_arms(windows, depth=wrong), labels)


def test_lineage_adds_links_but_does_not_move_the_ordered_centers():
    label = _clip(1)
    before = _prediction(label)
    lineage = _prediction(label, link=True)
    score._check_rosters(_arms([before], [lineage]), [label])
    shifted = deepcopy(lineage)
    shifted["frames"]["current"][0]["xy_m"][0] += .1
    with pytest.raises(ValueError, match="ordered original center"):
        score._check_rosters(_arms([before], [shifted]), [label])
    with pytest.raises(ValueError, match="overwrite"):
        score._check_rosters(_arms([lineage], [before]), [label])


def test_missing_windows_rejected_before_label_access(tmp_path, monkeypatch):
    p = tmp_path / "input.json"
    raw = json.dumps(_envelope(_arms([]))).encode()
    p.write_bytes(raw)
    monkeypatch.setattr(score, "_load_inputs", lambda *_: ({"anchors": [_clip(1)]}, {}, {}, {}))
    monkeypatch.setattr(score, "_check_independence", lambda _: None)
    monkeypatch.setattr(score, "_load_labels", lambda *_: pytest.fail("Opened training labels before input check"))
    with pytest.raises(ValueError, match="every fixed"):
        score.evaluate(p, hashlib.sha256(raw).hexdigest(), tmp_path / "result",
                       old_root=tmp_path / "old", expanded_root=tmp_path / "expanded")
    assert not (tmp_path / "result").exists()


def test_net_gate_and_tie_are_based_on_complete_official_passes():
    labels, groups, expanded = _labels_and_maps()
    no_link = [_prediction(c) for c in labels]
    linked = [_prediction(c, link=True) for c in labels]
    results, winner, policy = score._compare_arms(_arms(no_link, linked, linked), labels, groups, expanded)
    assert results["baseline"]["overall"]["current_matched"] == 8
    assert results["baseline"]["overall"]["passed"] == 0
    assert results["lineage_only"]["overall"]["passed"] == 8
    assert results["lineage_only"]["by_primary_kind"]["bicycle"]["passed"] == 1
    assert results["lineage_only"]["by_distance"]["gte_16m"]["passed"] == 3
    assert results["lineage_only"]["by_training_set"]["expanded96"]["passed"] == 7
    assert results["lineage_only"]["eligible"] and results["depth_and_lineage"]["eligible"]
    assert winner == "lineage_only"
    assert policy["allows_known_other_track_link"] is False


def test_same_actor_gains_dont_pass_distinct_actor_gate():
    labels = [_clip(i, day=1 + i % 3, actor="same_actor") for i in range(1, 9)]
    groups = {c["sample_token"]: score._group(c["recording"]) for c in labels}
    expanded = set(groups)
    no_link = [_prediction(c) for c in labels]
    linked = [_prediction(c, link=True) for c in labels]
    results, winner, _ = score._compare_arms(_arms(no_link, linked), labels, groups, expanded)
    assert results["lineage_only"]["vs_baseline"]["distinct_gained_primary_tracks"] == 1
    assert results["lineage_only"]["training_checks"]["gained_actor_support"] is False
    assert winner is None


def test_gain_spread_counts_positive_net_not_any_gain():
    labels, groups, expanded = _labels_and_maps()
    baseline = [_prediction(c, link=i == 6) for i, c in enumerate(labels)]
    candidate = [_prediction(c, link=i != 6) for i, c in enumerate(labels)]
    results, _, _ = score._compare_arms(_arms(baseline, depth=candidate), labels, groups, expanded)
    group = groups[labels[6]["sample_token"]]
    # One gained clip from this same day cancels out the lost one.
    delta = results["depth_and_lineage"]["vs_baseline"]
    assert delta["by_group_net"][group] == 0
    assert group in delta["expanded_groups_with_any_gain"]
    assert group not in delta["expanded_groups_with_net_gain"]


def test_increase_in_known_wrong_link_rejects_an_otherwise_good_variant():
    labels, groups, expanded = _labels_and_maps()
    baseline = [_prediction(c) for c in labels]
    candidate = [_prediction(c, link=True, wrong=i == 0) for i, c in enumerate(labels)]
    results, winner, _ = score._compare_arms(_arms(baseline, depth=candidate), labels, groups, expanded)
    output = results["depth_and_lineage"]
    assert output["overall"]["passed"] == 7
    assert output["overall"]["wrong_history_links"] == 1
    assert output["vs_baseline"]["new_wrong_history_clip_ids"] == [labels[0]["sample_token"]]
    assert output["training_checks"]["known_wrong_historical_links"] is False
    assert winner is None


def test_diagnostic_extra_cannot_promote():
    labels, groups, expanded = _labels_and_maps()
    no_link = [_prediction(c) for c in labels]
    perfect = [_prediction(c, link=True) for c in labels]
    results, winner, _ = score._compare_arms({**_arms(no_link), "diagnostic": perfect}, labels, groups, expanded)
    assert results["diagnostic"]["overall"]["passed"] == 8
    assert results["diagnostic"]["eligible"] is False and winner is None


def test_far_regression_blocks_promotion_despite_net_improvement():
    labels = [_clip(i, day=1 + i % 4, x=22. if i == 9 else 10.) for i in range(1, 10)]
    groups = {c["sample_token"]: score._group(c["recording"]) for c in labels}
    expanded = set(groups)
    baseline = [_prediction(c, link=i == 8) for i, c in enumerate(labels)]
    shifted = [_prediction(c, link=i < 8) for i, c in enumerate(labels)]
    results, winner, _ = score._compare_arms(_arms(baseline, depth=shifted), labels, groups, expanded)
    delta = results["depth_and_lineage"]["vs_baseline"]
    assert delta["overall"]["net"] == 7
    assert delta["far"]["net"] == -1
    assert results["depth_and_lineage"]["training_checks"]["far_noninferiority"] is False
    assert winner is None


def test_uncertified_training_root_rejected_before_index_or_labels(tmp_path):
    (tmp_path / "receipt.json").write_text('{"purpose": "development"}', encoding="utf-8")
    with pytest.raises(ValueError, match="preregistered SHA"):
        score._load_inputs(score.OLD, tmp_path)
