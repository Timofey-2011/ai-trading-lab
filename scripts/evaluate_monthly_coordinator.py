"""Fit a causal allocator of monthly virtual strategies and compare fixed portfolios."""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.audit_adaptive_returns import HISTORY, audit, load_baskets
from scripts.evaluate_adaptive_entries import CONFIRMATION, HOUR, OTHER, PAIRS, PATH, Rule, digest, fetch, periods, play, timestamp
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_five_percent import metrics
from scripts.evaluate_monthly_rotation import intervals
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.check_five_percent_history import DATA as EARLY


REPORT = Path(".local/monthly-coordinator.json")
EXPERTS = ("momentum", "slow_trend", "breakout")


@dataclass(frozen=True)
class Allocator:
    lookback: int
    downside: float
    slots: int
    cash_allowed: bool


def allocate(history, policy):
    """Rank strategies by trailing net return minus a penalty for below-zero months."""
    past = history[-policy.lookback:]
    if not past:
        raise ValueError("The monthly coordinator needs closed history")
    scores = {}
    for expert in EXPERTS:
        returns = [row[expert]["return_pct"] for row in past]
        scores[expert] = mean(returns) + policy.downside * mean(min(r, 0) for r in returns)
    ranked = sorted(EXPERTS, key=lambda e: (-scores[e], e))[:policy.slots]
    weights = {expert: 1 / policy.slots for expert in ranked if not policy.cash_allowed or scores[expert] > 0}
    return weights, scores


def weight_month(month, weights):
    fields = ("return_pct", "net_cents", "fees_cents", "friction_cents", "funding_cents")
    row = {field: sum(weight * month[e][field] for e, weight in weights.items()) for field in fields}
    return {"month": month["month"], **row, "trades": sum(month[e]["trades"] for e in weights),
            "weights": weights, "cash_share": 1 - sum(weights.values())}


def walk_forward(history, months, policy):
    seen = list(history)
    rows = []
    for month in months:
        if seen and seen[-1]["month"] >= month["month"]:
            raise ValueError("Monthly evaluation must follow its training data")
        weights, scores = allocate(seen, policy)
        rows.append({**weight_month(month, weights), "prior_scores_pct": scores})
        seen.append(month)
    return rows


def replay_experts(data, pairs, months, costs):
    market = data[0]
    configs = (("momentum", Rule(.4, 72), None), ("slow_trend", Rule(.6, 168), .025))
    runs = {e: play(market, months, pairs, r, 1, None, costs, details=True, forced_close=True, vol_target=v)["series"]
            for e, r, v in configs}
    runs["breakout"] = breakout(data, months, Breakout(336, 24, True, .025), costs, details=True)["series"]
    return [{"month": label, **{e: runs[e][i] for e in EXPERTS}}
            for i, (label, _, _) in enumerate(months)]


def describe(rows):
    return audit({"series": rows, "summary": metrics(rows)})


def choose(history, validation):
    candidates = []
    for args in product((3, 6, 12), (0, .5), (1, 2), (False, True)):
        policy = Allocator(*args)
        rows = walk_forward(history, validation, policy)
        summary = metrics(rows)
        # A zero median cannot outrank a positive typical month by sitting in cash.
        score = (summary["geometric_pct"] > 0, summary["median_pct"] > 0, summary["at_target"],
                 summary["positive"], summary["geometric_pct"])
        candidates.append({"policy": asdict(policy), "validation": summary, "score": score})
    return max(candidates, key=lambda x: x["score"]), candidates


def choose_fixed(validation_sets):
    candidates = []
    for parts in product(range(4), repeat=len(EXPERTS)):
        if sum(parts) != 4:
            continue
        weights = {expert: part/4 for expert, part in zip(EXPERTS, parts, strict=True) if part}
        summaries = [metrics([weight_month(m, weights) for m in months]) for months in validation_sets]
        score = (min(s["geometric_pct"] for s in summaries), min(s["median_pct"] for s in summaries),
                 sum(s["at_target"] for s in summaries))
        candidates.append({"weights": weights, "validation": summaries, "score": score})
    return max(candidates, key=lambda row: row["score"]), candidates


def compare(history, months, stressed, policy, fixed_weights):
    choices = walk_forward(history, stressed, policy)
    adaptive = []
    for month, choice in zip(months, choices, strict=True):
        if month["month"] != choice["month"]:
            raise ValueError("Stress and ordinary replay months differ")
        adaptive.append({**weight_month(month, choice["weights"]), "prior_scores_pct": choice["prior_scores_pct"]})
    variants = {"coordinator": adaptive, "fixed": [weight_month(m, fixed_weights) for m in months]}
    for expert in EXPERTS:
        variants[expert] = [weight_month(m, {expert: 1}) for m in months]
    variants["equal"] = [weight_month(m, dict.fromkeys(EXPERTS, 1/len(EXPERTS))) for m in months]
    return {"variants": {name: describe(rows) for name, rows in variants.items()},
            "paired_ci95_vs_equal": intervals(variants["coordinator"], variants["equal"])}


def main():
    earlier = study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                               allow_estimate=True)["pairs"])
    primary, wide, _ = load_baskets()
    core, expanded = study_data(primary), study_data(wide)
    start = periods(earlier[0], 2023, 2) + periods(earlier[0], 2024)
    history = replay_experts(earlier, PAIRS, start, STRESS)
    validation = replay_experts(core, PAIRS, periods(core[0], 2025), STRESS)
    winner, candidates = choose(history, validation)
    policy = Allocator(**winner["policy"])
    print("Frozen:", winner, flush=True)
    expanded_validation = replay_experts(expanded, tuple(wide), periods(expanded[0], 2025), STRESS)
    fixed, fixed_candidates = choose_fixed((validation, expanded_validation))
    print("Fixed weights:", fixed, flush=True)
    results = {}
    for label, data, pairs, context in (("primary", core, PAIRS, validation),
                                        ("transfer", expanded, tuple(wide), expanded_validation)):
        test_months = periods(data[0], 2026, last_month=11)
        stressed = replay_experts(data, pairs, test_months, STRESS)
        results[label] = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS)):
            test = stressed if case == "stress" else replay_experts(data, pairs, test_months, costs)
            # Use stressed hypothetical outcomes consistently for each subsequent monthly decision.
            outcome = compare(context, test, stressed, policy, fixed["weights"])
            results[label][case] = outcome
            print(label, case, {k: (round(v["summary"]["mean_pct"], 2), v["summary"]["positive"],
                                    round(v["summary"]["worst_pct"], 2), v["summary"]["at_target"])
                                for k, v in outcome["variants"].items()}, flush=True)
    save_report({"source": "binance-usdm-perpetual", "budget_cents": BUDGET, "pairs": PAIRS,
                 "transfer_pairs": tuple(wide), "snapshot_sha256": {p.name: digest(p) for p in (EARLY, PATH, HISTORY, OTHER, CONFIRMATION)},
                 "selection_period_utc": ["2025-01", "2025-12"], "test_period_utc": ["2026-01", "2026-11"],
                 "winner": winner, "candidates": candidates, "fixed": fixed, "fixed_candidates": fixed_candidates,
                 "results": results}, REPORT)


if __name__ == "__main__":
    main()
