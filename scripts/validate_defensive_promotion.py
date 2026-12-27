"""Verify the frozen 90-hour filter before considering promotion."""

import json
from dataclasses import asdict, replace
from itertools import chain
from math import isclose
from pathlib import Path
from statistics import median

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import (
    PROFIT_REPORT, RETURN_REPORT, RETURN_RULES, WINDOWS, evaluate, summary,
)
from scripts.evaluate_defensive_fictional_years import scenario_years
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, bear_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/defensive-promotion-validation.json")
CANDIDATE = "avoid_shock_and_pause_breakouts"
RULES = {"current_defensive": ("none", "original_breakout"),
         "90h": RETURN_RULES["90h"], CANDIDATE: RETURN_RULES[CANDIDATE]}
ORDINARY_SEEDS = tuple(range(903201, 903209))
BEAR_SEEDS = tuple(range(904101, 904113))
COST_CASES = {"research": STRESS,
              "extra_25pct": replace(STRESS, fee_bps=13, spread_bps=10, slippage_bps=8),
              "extra_50pct": replace(STRESS, fee_bps=15, spread_bps=12, slippage_bps=9)}


def metrics(rows):
    hourly = summary(rows, factor_field="hourly_factors")["hourly_drawdown_pct"]
    return {**summary(rows), "hourly_drawdown_pct": hourly}


def simulated_years(frozen):
    runs = {"ordinary": [], "bear": []}
    ordinary = (("ordinary", name, seed, contracts) for name, seed, contracts in scenario_years(ORDINARY_SEEDS))
    bear = (("bear", "prolonged_selloff_with_squeezes", seed,
             fictional_contracts(seed=seed, regimes=REGIMES, generate_moves=bear_moves, warmup_days=45))
            for seed in BEAR_SEEDS)
    for group, name, seed, contracts in chain(ordinary, bear):
        data = study_data(contracts)
        windows = [(data, None, *month) for month in periods(data[0], YEAR)]
        allocations = window_allocations(windows, frozen)
        outcomes = evaluate(windows, allocations, frozen, RULES, test_entries=True, include_hourly=True)
        runs[group].append({"scenario": name, "seed": seed,
                            "results": {key: metrics(rows) for key, rows in outcomes.items()}})
    return runs


def stress_summary(runs):
    return {key: {
        "median_pct": median(row["results"][key]["compounded_pct"] for row in runs),
        "worst_pct": min(row["results"][key]["compounded_pct"] for row in runs),
        "median_hourly_drawdown_pct": median(row["results"][key]["hourly_drawdown_pct"] for row in runs),
        "worst_hourly_drawdown_pct": max(row["results"][key]["hourly_drawdown_pct"] for row in runs),
        "wins_vs_90h": sum(row["results"][key]["compounded_pct"] > row["results"]["90h"]["compounded_pct"]+1e-10
                           for row in runs),
    } for key in RULES}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[MODE]["monthly"]
    base = json.loads(PROFIT_REPORT.read_text(encoding="utf-8"))["historical_monthly"]["short_exit_90h"]
    expected = json.loads(RETURN_REPORT.read_text(encoding="utf-8"))["historical_monthly"][CANDIDATE]
    historical = {}
    for case, costs in COST_CASES.items():
        rows = evaluate(historical_windows(), allocations, frozen, RULES, base if case == "research" else None,
                        test_entries=True, costs=costs, include_hourly=True)
        if case == "research":
            for new, old in zip(rows[CANDIDATE], expected, strict=True):
                if new["month"] != old["month"] or not isclose(new["return_pct"], old["return_pct"], abs_tol=1e-9):
                    raise ValueError(f"Frozen candidate differs in {new['month']}")
        historical[case] = {key: {window: metrics([row for row in leg if start <= row["month"] <= end])
                                 for window, (start, end) in WINDOWS.items()} for key, leg in rows.items()}
        print(case, {key: [(window, round(value["annualized_pct"], 2), round(value["hourly_drawdown_pct"], 2))
                           for window, value in score.items()] for key, score in historical[case].items()}, flush=True)
    runs = simulated_years(frozen)
    stress = {group: stress_summary(batch) for group, batch in runs.items()}
    for group, score in stress.items():
        print(group, score, flush=True)
    # A primary-mode change requires better historical returns and no worse hourly risk.
    # On fresh simulations, both median return and the worst drawdown must hold up.
    checks = {
        "higher_historical_return": all(
            suite[CANDIDATE][window]["annualized_pct"] >= suite[key][window]["annualized_pct"]
            for suite in historical.values() for window in ("full", "later") for key in ("90h", "current_defensive")),
        "historical_hourly_risk_holds": all(
            suite[CANDIDATE][window]["hourly_drawdown_pct"] <= suite[key][window]["hourly_drawdown_pct"]
            for suite in historical.values() for window in ("full", "later") for key in ("90h", "current_defensive")),
        "fresh_synthetic_return_holds": all(
            suite[CANDIDATE]["median_pct"] >= suite[key]["median_pct"]
            for suite in stress.values() for key in ("90h", "current_defensive")),
        "fresh_synthetic_hourly_risk_holds": all(
            suite[CANDIDATE]["worst_hourly_drawdown_pct"] <= suite[key]["worst_hourly_drawdown_pct"]
            for suite in stress.values() for key in ("90h", "current_defensive")),
    }
    save_report({"candidate": CANDIDATE, "rules": RULES, "costs": {k: asdict(v) for k, v in COST_CASES.items()},
                 "historical": historical, "synthetic_summary": stress, "synthetic": runs,
                 "promotion_checks": checks, "promotion_passed": all(checks.values())}, REPORT)
    print("Promotion checks:", checks, flush=True)


if __name__ == "__main__":
    main()
