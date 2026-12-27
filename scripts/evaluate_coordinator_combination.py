"""Compare combinations of the main coordinator and the updated hybrid."""

import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_hybrid import (
    ALLOCATION_REPORT, CONTROLS, PRIMARY_MODE, REFINEMENTS, simulate, stress_test, summarize,
)
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_hybrid_synthetic_years import SCENARIOS, SEEDS, aggregate, moves, run_year
from scripts.evaluate_synthetic_year import fictional_contracts
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-combination.json")
CONTENDERS = {"primary": CONTROLS["primary"], "updated_hybrid": REFINEMENTS["daily_exit_with_2pct_buffer"]}
COMBINATIONS = {
    "early_long_only": ("rising_market", "always_fast"),
    "buffer_only": ("never", "buffer_2pct"),
    "efficient_early_long": ("rising_efficiently", "always_fast"),
    "early_long_with_selective_buffer": ("rising_market", "buffer_during_selloff"),
    "efficient_early_long_with_selective_buffer": ("rising_efficiently", "buffer_during_selloff"),
    "selective_buffer_only": ("never", "buffer_during_selloff"),
}


def main():
    allocations = json.loads(ALLOCATION_REPORT.read_text(encoding="utf-8"))[PRIMARY_MODE]["monthly"]
    rules = {**CONTENDERS, **COMBINATIONS}
    monthly = simulate(historical_windows(), allocations, rules)
    historical = {name: summarize(rows) for name, rows in monthly.items()}
    # Freeze the choice on the first 51 months using the earlier balance criterion.
    baseline = historical["primary"]
    eligible = [key for key in COMBINATIONS
                if historical[key]["2022"]["compounded_pct"] >= baseline["2022"]["compounded_pct"]
                and historical[key]["development"]["month_end_drawdown_pct"]
                <= baseline["development"]["month_end_drawdown_pct"]]
    selected = max(eligible, key=lambda key: historical[key]["development"]["annualized_pct"], default=None)
    alternatives = [key for key in COMBINATIONS
                    if historical[key]["2022"]["compounded_pct"] >= baseline["2022"]["compounded_pct"]]
    defensive = min(alternatives, key=lambda key: historical[key]["development"]["month_end_drawdown_pct"],
                    default=None)
    print("Selected:", selected, flush=True)
    for key, scores in historical.items():
        print(key, [(window, round(scores[window]["annualized_pct"], 2),
                     round(scores[window]["month_end_drawdown_pct"], 2))
                    for window in ("full", "development", "recent", "2022")], flush=True)
    finalists = dict(CONTENDERS)
    for candidate in (selected, defensive):
        if candidate is not None:
            finalists[candidate] = rules[candidate]
    bear = stress_test(finalists)
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    scenarios = {}
    for index, (name, (quarters, noise, relative)) in enumerate(SCENARIOS.items()):
        regimes = [(name, quarters[quarter]/730, noise, .00006*np.sign(quarters[quarter]))
                   for quarter in range(4) for _ in range(3)]
        generate = partial(moves, relative=relative, rebounds=name == "decline_with_rebounds")
        runs = [run_year(fictional_contracts(seed=seed+100*index, regimes=regimes,
                                            generate_moves=generate, warmup_days=45), frozen, finalists)
                for seed in SEEDS]
        scenarios[name] = runs
    pooled = aggregate([run for runs in scenarios.values() for run in runs], finalists)
    print("Bear medians:", {key: round(row["median_pct"], 2) for key, row in bear.items()})
    print("Ordinary medians:", {key: round(row["median_pct"], 2) for key, row in pooled.items()})
    save_report({"selected": selected, "defensive_candidate": defensive, "rules": rules,
                 "historical": historical, "monthly": monthly,
                 "synthetic_bear": bear, "synthetic_ordinary": pooled}, REPORT)


if __name__ == "__main__":
    main()
