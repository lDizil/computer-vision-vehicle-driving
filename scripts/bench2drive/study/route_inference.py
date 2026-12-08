"""Paired route-cluster estimators; no simulator or scientific runtime required."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random


BOOTSTRAP_SAMPLES = 10_000
ANALYSIS_SEED = 20_261_207
COMPARISONS = (("D", "A"), ("B", "A"), ("C", "A"), ("D", "C"), ("D", "B"))
CONTACT_TARGET = 0.75
SUCCESS_MARGIN_PP = -5.0


@dataclass(frozen=True)
class RoutePair:
    route_id: str
    seed: int
    base: bool | None
    alternative: bool | None
    loss_reason: str | None = None


def estimate(pairs: list[RoutePair], good_event: bool, relative: bool, *, bootstrap: bool = True) -> dict:
    clusters = defaultdict(Counter)
    loss = Counter()
    transitions = Counter()
    base_seen = alt_seen = base_all = alt_all = 0
    for pair in pairs:
        if pair.base is not None:
            base_seen += 1
            base_all += pair.base
        if pair.alternative is not None:
            alt_seen += 1
            alt_all += pair.alternative
        if pair.base is None or pair.alternative is None:
            loss[pair.loss_reason or "outcome_unavailable"] += 1
            continue
        cluster = clusters[pair.route_id]
        cluster["n"] += 1
        cluster["b"] += pair.base
        cluster["a"] += pair.alternative
        if pair.base == pair.alternative:
            transitions["unchanged"] += 1
        elif pair.alternative == good_event:
            transitions["alternative_better"] += 1
        else:
            transitions["base_better"] += 1
    route_totals = [(c["n"], c["b"], c["a"]) for _, c in sorted(clusters.items())]
    n, b, a = map(sum, zip(*route_totals)) if route_totals else (0, 0, 0)
    direction = 1 if good_event else -1
    route_deltas = [direction * (rc_a - rc_b) for _, rc_b, rc_a in route_totals]
    result = {
        "planned_pairs": len(pairs), "matched_pairs": n, "paired_routes": len(route_totals),
        "excluded_by_reason": dict(sorted(loss.items())),
        "base_events": b, "alternative_events": a, "rate_unit": "fraction of matched route × seed episodes",
        "base_rate": b / n if n else None, "alternative_rate": a / n if n else None,
        "difference_pp": 100 * (a - b) / n if n else None, "difference_ci95_pp": None,
        "pairs_better_alternative": transitions["alternative_better"],
        "pairs_better_base": transitions["base_better"], "pairs_tied": transitions["unchanged"],
        "routes_better_alternative": sum(delta > 0 for delta in route_deltas),
        "routes_better_base": sum(delta < 0 for delta in route_deltas),
        "routes_tied": sum(delta == 0 for delta in route_deltas),
        "routes_with_base_events": sum(bj > 0 for _, bj, _ in route_totals),
        "routes_with_alternative_events": sum(aj > 0 for _, _, aj in route_totals),
        "missing_pair_sensitivity": _missing_bounds(len(pairs), base_seen, alt_seen, base_all, alt_all, relative),
        "leave_one_route_out": _leave_one_out(route_totals, n, b, a, relative),
        "p_cluster_sign_flip_two_sided": _sign_flip(route_deltas) if len(route_totals) >= 2 else None,
    }
    if relative:
        result.update(ratio=a / b if b else None,
                      ratio_reason=None if b else ("zero_base_contacts" if n else "no_matched_pairs"),
                      ratio_ci95=None)
    if bootstrap and len(route_totals) >= 2:
        result.update(_bootstrap(route_totals, relative and b > 0))
    return result


def _bootstrap(routes: list[tuple[int, int, int]], ratio: bool) -> dict:
    randomizer = random.Random(ANALYSIS_SEED)
    differences, ratios_lower, ratios_upper = [], [], []
    zero_baseline = zero_both = 0
    # One draw selects the whole route cluster with both arms and all its paired seeds.
    for _ in range(BOOTSTRAP_SAMPLES):
        total = base = alt = 0
        for n, b, a in randomizer.choices(routes, k=len(routes)):
            total += n
            base += b
            alt += a
        differences.append(100 * (alt - base) / total)
        if base:
            if ratio:
                ratios_lower.append(alt / base)
                ratios_upper.append(alt / base)
        else:
            zero_baseline += 1
            zero_both += alt == 0
            if ratio:
                # Do not silently drop draws where the denominator is zero. At 0/0 the
                # draw is compatible with every nonnegative ratio, not with a known RR.
                ratios_lower.append(math.inf if alt else 0.0)
                ratios_upper.append(math.inf)
    result = {"difference_ci95_pp": _interval(differences, differences),
              "bootstrap_samples": BOOTSTRAP_SAMPLES, "bootstrap_seed": ANALYSIS_SEED,
              "bootstrap_draws_without_base_events": zero_baseline,
              "bootstrap_draws_with_no_events_in_either_arm": zero_both}
    if ratio:
        result["ratio_ci95"] = _interval(ratios_lower, ratios_upper)
    return result


def _interval(lower_values: list[float], upper_values: list[float]) -> dict:
    # Outward rounding to observed order statistics avoids interpolating a finite
    # quantile into infinity, and permits strict JSON (unbounded upper -> null).
    low = sorted(lower_values)[math.floor((len(lower_values) - 1) * 0.025)]
    high = sorted(upper_values)[math.ceil((len(upper_values) - 1) * 0.975)]
    return {"lower": low if math.isfinite(low) else None, "upper": high if math.isfinite(high) else None,
            "lower_unbounded": not math.isfinite(low), "upper_unbounded": not math.isfinite(high)}


def _missing_bounds(n: int, b_seen: int, a_seen: int, b: int, a: int, ratio: bool) -> dict:
    if not n:
        return {"difference_range_pp": None}
    b_max, a_max = b + n - b_seen, a + n - a_seen
    out = {"base_missing_episodes": n - b_seen, "alternative_missing_episodes": n - a_seen,
           "difference_range_pp": [100 * (a - b_max) / n, 100 * (a_max - b) / n]}
    if ratio:
        out["ratio_range"] = {"lower": a / b_max if b_max else None,
                              "upper": a_max / b if b else None,
                              "upper_unbounded": b == 0 and b_max > 0}
    return out


def _leave_one_out(routes: list[tuple[int, int, int]], n: int, b: int, a: int, ratio: bool) -> dict:
    rest = [(n - r_n, b - r_b, a - r_a) for r_n, r_b, r_a in routes if n > r_n]
    differences = [100 * (aj - bj) / nj for nj, bj, aj in rest]
    out = {"routes_removed_one_at_a_time": len(rest), "difference_range_pp": _range(differences)}
    if ratio:
        out["ratio_defined_range"] = _range([aj / bj for _, bj, aj in rest if bj])
        out["removals_with_undefined_ratio"] = sum(bj == 0 for _, bj, _ in rest)
    return out


def _range(values: list[float]) -> list[float] | None:
    return [min(values), max(values)] if values else None


def _sign_flip(route_deltas: list[int]) -> float:
    observed = abs(sum(route_deltas))
    if observed == 0:
        return 1.0
    # Convolution of integer cluster contrasts gives an exact two-sided paired
    # sign-flip p-value without enumerating every 2^R sign vector separately.
    frequencies = {0: 1}
    for delta in filter(None, route_deltas):
        following = Counter()
        for total, multiplicity in frequencies.items():
            following[total - delta] += multiplicity
            following[total + delta] += multiplicity
        frequencies = following
    return sum(count for total, count in frequencies.items() if abs(total) >= observed) / sum(frequencies.values())


def holm(p_values: dict[str, float | None]) -> dict[str, float | None]:
    ordered = sorted(p_values, key=lambda x: (1.0 if p_values[x] is None else p_values[x], x))
    corrected = {}
    last = 0.0
    for index, key in enumerate(ordered):
        p = p_values[key]
        if p is None:
            corrected[key] = None
            continue
        last = max(last, min(1.0, p * (len(ordered) - index)))
        corrected[key] = last
    return corrected


def conclusions(contact: dict, success: dict, qualifies: bool, contact_prefix: int, success_prefix: int) -> list[dict]:
    return [
        _criterion("independent_conflict_contact_ratio_D/A", contact, "ratio", CONTACT_TARGET, True,
                   qualifies, contact_prefix),
        _criterion("independent_completion_difference_D−A", success, "difference_pp", SUCCESS_MARGIN_PP, False,
                   qualifies, success_prefix),
    ]


def _criterion(name: str, estimate: dict, key: str, threshold: float, lower_is_better: bool,
               qualifies: bool, verified_prefixes: int) -> dict:
    ci_name = "ratio_ci95" if key == "ratio" else "difference_ci95_pp"
    ci = estimate[ci_name]
    n = estimate["matched_pairs"]
    result = {"criterion": name, "threshold": threshold, "operator": "≤" if lower_is_better else "≥",
              "unit": "rate ratio" if key == "ratio" else "percentage points", "estimate": estimate[key],
              "ci95": ci, "planned_pairs": estimate["planned_pairs"], "matched_pairs": n,
              "paired_routes": estimate["paired_routes"], "verified_prefixes": verified_prefixes,
              "status": "undetermined"}
    if n == 0:
        result["reason"] = "no_matched_independent_episodes"
    elif not qualifies:
        result["reason"] = "requires_frozen_official_220_route_matrix"
    elif n != estimate["planned_pairs"]:
        result["reason"] = "independent_pairs_missing"
    elif n != verified_prefixes:
        result["reason"] = "causal_prefix_not_verified_for_all_pairs"
    elif ci is None:
        result["reason"] = estimate.get("ratio_reason") or "fewer_than_two_paired_route_clusters"
    elif lower_is_better and ci["upper"] is not None and ci["upper"] <= threshold:
        result.update(status="met", reason="interval_within_target")
    elif not lower_is_better and ci["lower"] is not None and ci["lower"] >= threshold:
        result.update(status="met", reason="interval_within_target")
    elif lower_is_better and (ci["lower_unbounded"] or ci["lower"] > threshold):
        result.update(status="not_met", reason="interval_entirely_outside_target")
    elif not lower_is_better and (ci["upper"] is not None and ci["upper"] < threshold):
        result.update(status="not_met", reason="interval_entirely_outside_target")
    else:
        result["reason"] = "interval_crosses_threshold"
    return result
