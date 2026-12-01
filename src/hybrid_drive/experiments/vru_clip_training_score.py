"""Compare frozen causal-tracker predictions on the two training corpora only."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from hybrid_drive.experiments import vru_clip_metrics
from hybrid_drive.experiments.bounded_io import decode_json, read_bounded
from hybrid_drive.experiments.temporal_vru_data import INDEX_LIMIT, LABEL_LIMIT
from hybrid_drive.experiments.vru_chain_capture import ensure_new_output, save_sealed, sealed_read
from hybrid_drive.experiments.vru_clip_data import _CorpusProfile, _Selection, _group, _validate_index, _validate_labels
from hybrid_drive.experiments.vru_clip_metrics import _read_frames, _validate_links, summarize_vru_clips


SCHEMA = "mv-causal-temporal-training-predictions-v1"
RECEIPT_SCHEMA = "mv-causal-temporal-training-eval-v1"
BASELINE = "baseline"
CANDIDATES = ("lineage_only", "depth_and_lineage")
LOOKBACK = ("older", "previous", "current")
BANDS = ("lt_8m", "8_to_lt_16m", "gte_16m")
KINDS = ("person", "bicycle")
TRAINING_GATES = {
    "min_net_complete_passes": 6,
    "min_expanded_net_complete_passes": 4,
    "min_expanded_groups_with_net_gain": 3,
    "min_distinct_gained_primary_tracks": 5,
    "max_complete_pass_losses": 4,
    "max_wrong_historical_links_increase": 0,
    "min_far_complete_passes_delta": 0,
}


@dataclass(frozen=True)
class _Source:
    name: str
    family: str
    source_sha256: str
    plan_sha256: str
    input_sha256: str
    labels_sha256: str
    receipt_sha256: str
    selection: _Selection

    @property
    def profile(self):
        return _CorpusProfile(
            self.family + "-plan-v1",
            self.family + "-inputs-v1",
            self.family + "-labels-v1",
            self.source_sha256,
            self.selection,
        )


OLD = _Source(
    "old48",
    "mv-far-training",
    "3fa2113e44afde37e65c44df06fa3948343c8ae10ec41aa5e0c33b4b2f6b72a1",
    "cb844f50deb2d732a2315a93933e59cd17600cd29e3ac1563c119e8091f316df",
    "d9a4f0c3113bb51916e6c2d42550fba1004dea847106f5cdfbd5480bab2c41aa",
    "12db981d1e3074a276b983fabaaa0b1a85fb2fdfd05390eabd2e3e3313b2deba",
    "0de8f0ed767178007772c1ee5c3407426277b9e60eb7de4f8f0788b243ec11f2",
    _Selection(16, 4, 16),
)
EXPANDED = _Source(
    "expanded96",
    "mv-expanded-training",
    "009ce3f5699d720cceb7420ee6fa24db74f7f178d93b0ff7bab664429706542f",
    "4775144e5bdf8d912592dbdcdd996254845aacba17652d15390ce288bd08a1d6",
    "9838180bafd003b2bc5fae71810895f24a834313620b88f1a7cdc9d8c111b20c",
    "914d27a5d393b924a384611ff9e24a151b0d222b23db479aea290e8f1b5f6432",
    "d9d9c18f262e9a1373a096fc3c6106c3faceaf0f05a8f27d2535d477e94243a4",
    _Selection(32, 7, 18),
)
SOURCES = (OLD, EXPANDED)


def evaluate(predictions_path: Path, predictions_sha256: str, output_dir: Path, *,
             old_root: Path, expanded_root: Path) -> dict:
    """Prevalidate the complete input-only artifact, then open the fixed training labels."""
    ensure_new_output(output_dir)
    predictions = sealed_read(predictions_path, predictions_sha256)
    arms = _check_header(predictions)
    roots = (old_root, expanded_root)
    inputs = tuple(_load_inputs(source, root) for source, root in zip(SOURCES, roots, strict=True))
    _check_independence(inputs)
    anchors = [row for index, _, _, _ in inputs for row in index["anchors"]]
    _check_rosters(arms, anchors)

    labels = [row for source, root, (index, _, _, plan) in zip(SOURCES, roots, inputs, strict=True)
              for row in _load_labels(source, root, index, plan)]
    groups = {row["sample_token"]: _group(row["recording"]) for row in anchors}
    expanded = {row["sample_token"] for row in inputs[1][0]["anchors"]}
    results, eligible, scorer_policy = _compare_arms(arms, labels, groups, expanded)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "scope": "training-only causal triplets; not development60, control120 or safety validation",
        "predictions_sha256": predictions_sha256,
        "evaluation_access": False,
        "evaluator_sha256": sha256(read_bounded(Path(__file__).resolve(), 256 * 1024)).hexdigest(),
        "unchanged_scorer_sha256": sha256(read_bounded(Path(vru_clip_metrics.__file__).resolve(), 256 * 1024)).hexdigest(),
        "sources": [_source_summary(s, g) for s, (_, g, _, _) in zip(SOURCES, inputs, strict=True)],
        "scoring": scorer_policy,
        "training_gates": TRAINING_GATES,
        "selection_policy": "max expanded net gain, then max all-clips net gain, then lineage_only",
        "known_wrong_link_unit": "one official other_track judgement per evaluated clip and historical phase",
        "gained_actor_unit": "distinct official primary_id among newly passing clips",
        "eligible_arm": eligible,
        "results": results,
    }
    digest = save_sealed(output_dir, "receipt.json", receipt)
    return {"receipt_sha256": digest, "eligible_arm": eligible, "summary": {
        name: result["overall"] for name, result in results.items()
    }}


def _check_header(predictions):
    if (not isinstance(predictions, dict) or predictions.get("schema") != SCHEMA
            or predictions.get("labels_read") is not False
            or predictions.get("source_hashes") != [source.input_sha256 for source in SOURCES]):
        raise ValueError("Expected sealed input-only predictions for exactly the two ordered training indices")
    arms = predictions.get("arms")
    if not isinstance(arms, dict) or not {BASELINE, *CANDIDATES} <= arms.keys():
        raise ValueError("Expected the baseline and both preregistered causal variants")
    if any(not isinstance(name, str) or not name for name in arms):
        raise ValueError("Expected distinct non-empty arm names")
    return arms


def _pinned_json(path, maximum, expected):
    raw = read_bounded(path, maximum)
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Training artifact no longer matches its preregistered SHA-256")
    return decode_json(raw)


def _load_inputs(source, root):
    receipt = _pinned_json(root / "receipt.json", 64 * 1024, source.receipt_sha256)
    if (receipt.get("purpose") != "training_only" or receipt.get("source_sha256") != source.source_sha256
            or receipt.get("plan_sha256") != source.plan_sha256 or receipt.get("input_sha256") != source.input_sha256
            or receipt.get("labels_sha256") != source.labels_sha256 or receipt.get("clips") != source.selection.total):
        raise ValueError("Unexpected training provenance or receipt cohort")
    index = _pinned_json(root / "corpus/inputs/index.json", INDEX_LIMIT, source.input_sha256)
    _validate_index(index, profile=source.profile)
    groups = Counter(_group(anchor["recording"]) for anchor in index["anchors"])
    if (index["plan_sha256"] != source.plan_sha256 or groups != receipt["groups"]
            or len(groups) != source.selection.min_groups or len(index["frames"]) != receipt["frames"]):
        raise ValueError("Index and receipt must certify the exact training groups and frames")
    plan = _pinned_json(root / "plan.json", 256 * 1024, source.plan_sha256)
    if (plan.get("schema") != source.profile.plan_schema or plan.get("source_sha256") != source.source_sha256
            or not isinstance(plan.get("clips"), list) or len(plan["clips"]) != len(index["anchors"])
            or any(any(row[k] != value for k, value in anchor.items())
                   for row, anchor in zip(plan["clips"], index["anchors"], strict=True))):
        raise ValueError("Training plan must bind the ordered corpus and observation keys")
    return index, groups, receipt, plan


def _check_independence(inputs):
    (old, old_groups, _, _), (expanded, expanded_groups, receipt, _) = inputs
    excluded = receipt["excluded_groups"]
    if (set(old_groups) & set(expanded_groups) or set(old["frames"]) & set(expanded["frames"])
            or set(old_groups) != set(excluded["original_train48_roster"])
            or (set(old_groups) | set(expanded_groups)) & (
                set(excluded["dev60_roster"]) | set(excluded["control120_planning_roster"]))):
        raise ValueError("The two training cohorts and published evaluation-exclusion rosters must be disjoint")


def _check_rosters(arms, anchors):
    for windows in arms.values():
        if not isinstance(windows, list) or len(windows) != len(anchors):
            raise ValueError("Every arm must cover every fixed training window")
        for anchor, row in zip(anchors, windows, strict=True):
            if not isinstance(row, dict) or _key(row) != _key(anchor):
                raise ValueError("Prediction order or identity differs from the ordered training indices")
            _validate_links(_read_frames(row, "object_id"))

    for old, new in zip(arms[BASELINE], arms["lineage_only"], strict=True):
        for phase in LOOKBACK:
            pairs = zip(old["frames"][phase], new["frames"][phase], strict=True)
            for b, a in pairs:
                if any(b[k] != a[k] for k in ("object_id", "kind", "xy_m")):
                    raise ValueError("Lineage-only must preserve every ordered original center")
                if b["previous_object_id"] is not None and a["previous_object_id"] != b["previous_object_id"]:
                    raise ValueError("Lineage-only may not overwrite an existing historical link")


def _load_labels(source, root, index, plan):
    labels = _pinned_json(root / "corpus/labels/labels.json", LABEL_LIMIT, source.labels_sha256)
    _validate_labels(labels, index, source.input_sha256, profile=source.profile)
    if any(row["primary_id"] != planned["primary_id"]
           for row, planned in zip(labels["rows"], plan["clips"], strict=True)):
        raise ValueError("The frozen training plan fixed a different primary track")
    return labels["rows"]


def _source_summary(source, groups):
    return {
        "name": source.name,
        "index_sha256": source.input_sha256,
        "labels_sha256": source.labels_sha256,
        "receipt_sha256": source.receipt_sha256,
        "plan_sha256": source.plan_sha256,
        "groups": dict(sorted(groups.items())),
        "interpretation": ("Legacy calibration groups; diagnostic, not an independent evaluation of prior calibration."
                           if source is OLD else "Additional disjoint training groups; not a benchmark result."),
    }


def _key(row):
    return row.get("sample_token"), row.get("recording")


def _compare_arms(arms, labels, groups, expanded):
    count = len(labels)
    official = {name: summarize_vru_clips(rows, labels, expected_count=count, required_pass=(2*count + 2)//3)
                for name, rows in arms.items()}
    baseline = official[BASELINE]["rows"]
    scorer_policy = official[BASELINE]["policy"]
    results = {}
    for name, result in official.items():
        if result["policy"] != scorer_policy:
            raise ValueError("Scoring policies changed between arms")
        rows = result["rows"]
        metrics = _breakdown(rows, groups, expanded)
        if metrics["overall"]["passed"] != result["counts"]["passed"]:
            raise ValueError("Training rollup differs from the official complete-clip scorer")
        delta = None if name == BASELINE else _difference(baseline, rows, groups, expanded)
        checks = _gate(delta) if name in CANDIDATES else {}
        results[name] = {**metrics, "by_row": rows, "vs_baseline": delta,
                         "training_checks": checks, "eligible": bool(checks) and all(checks.values())}
    eligible = [name for name in CANDIDATES if results[name]["eligible"]]
    winner = max(
        eligible,
        key=lambda n: (results[n]["vs_baseline"]["expanded96"]["net"],
                       results[n]["vs_baseline"]["overall"]["net"],
                       n == "lineage_only"),
        default=None,
    )
    return results, winner, scorer_policy


def _breakdown(rows, groups, expanded):
    by_group, by_dist, by_kind, by_set = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        key = row["sample_token"]
        by_group[groups[key]].append(row)
        by_dist[row["distance_band"]].append(row)
        by_kind[row["primary_kind"]].append(row)
        by_set["expanded96" if key in expanded else "old48"].append(row)
    return {"overall": _summary(rows), "by_training_set": {s.name: _summary(by_set[s.name]) for s in SOURCES},
            "by_group": {g: _summary(v) for g, v in sorted(by_group.items())},
            "by_distance": {b: _summary(by_dist[b]) for b in BANDS},
            "by_primary_kind": {k: _summary(by_kind[k]) for k in KINDS}}


def _summary(rows):
    return {"clips": len(rows), "passed": sum(r["passed"] for r in rows),
            "current_matched": sum(r["current_object_id"] is not None for r in rows),
            "wrong_history_links": sum(_wrong(r) for r in rows),
            "wrong_history_clips": sum(_wrong(r) != 0 for r in rows),
            "failure_reasons": dict(sorted(Counter(r["reason"] for r in rows if not r["passed"]).items()))}


def _wrong(row):
    return sum(link["status"] == "other_track" for link in row["history"].values())


def _difference(base, candidate, groups, expanded):
    gained, lost, newly_wrong = [], [], []
    net_by_group = Counter(dict.fromkeys(groups.values(), 0))
    for b, a in zip(base, candidate, strict=True):
        tok = a["sample_token"]
        if (_key(b), b["primary_id"], b["distance_band"]) != (_key(a), a["primary_id"], a["distance_band"]):
            raise ValueError("Scored rosters, actors or distance bands changed")
        delta = int(a["passed"]) - int(b["passed"])
        net_by_group[groups[tok]] += delta
        if delta == 1:
            gained.append(a)
        elif delta == -1:
            lost.append(a)
        if _wrong(a) and not _wrong(b):
            newly_wrong.append(tok)
    expanded_groups = {groups[t] for t in expanded}
    def delta_block(new, dropped):
        return {"gained": len(new), "lost": len(dropped), "net": len(new) - len(dropped)}
    return {
        "overall": delta_block(gained, lost),
        "expanded96": delta_block([r for r in gained if r["sample_token"] in expanded],
                                  [r for r in lost if r["sample_token"] in expanded]),
        "far": delta_block([r for r in gained if r["distance_band"] == "gte_16m"],
                           [r for r in lost if r["distance_band"] == "gte_16m"]),
        "by_group_net": dict(sorted(net_by_group.items())),
        "expanded_groups_with_net_gain": sorted(g for g in expanded_groups if net_by_group[g] > 0),
        "expanded_groups_with_any_gain": sorted({groups[r["sample_token"]] for r in gained
                                                if r["sample_token"] in expanded}),
        "distinct_gained_primary_tracks": len({r["primary_id"] for r in gained}),
        "wrong_historical_links_delta": sum(_wrong(r) for r in candidate) - sum(_wrong(r) for r in base),
        "new_wrong_history_clip_ids": newly_wrong,
        "gained_clip_ids": [r["sample_token"] for r in gained],
        "lost_clip_ids": [r["sample_token"] for r in lost],
    }


def _gate(delta):
    g = TRAINING_GATES
    return {
        "net_complete_pass_gain": delta["overall"]["net"] >= g["min_net_complete_passes"],
        "expanded_net_gain": delta["expanded96"]["net"] >= g["min_expanded_net_complete_passes"],
        "gain_spread": len(delta["expanded_groups_with_net_gain"]) >= g["min_expanded_groups_with_net_gain"],
        "gained_actor_support": delta["distinct_gained_primary_tracks"] >= g["min_distinct_gained_primary_tracks"],
        "losses": delta["overall"]["lost"] <= g["max_complete_pass_losses"],
        "known_wrong_historical_links": delta["wrong_historical_links_delta"] <= g["max_wrong_historical_links_increase"],
        "far_noninferiority": delta["far"]["net"] >= g["min_far_complete_passes_delta"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", required=True, type=Path)
    parser.add_argument("--expanded-root", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.predictions, args.sha256, args.out_dir, old_root=args.old_root, expanded_root=args.expanded_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
