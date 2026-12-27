"""Validate the frozen primary virtual coordinator on new irregular price paths."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_final_comparison import compare_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, NEIGHBORS_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-primary-irregular-fresh.json")
SEEDS = tuple(range(1119201, 1119207))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=SEEDS[0])
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    models = {name: Comparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20, context=context))
              for name, context in (("previous_neighbors", False), ("context_neighbors", True))}
    compare_windows(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen,
                    models=models, historical=True)
    output = {}
    for index, scenario in enumerate(SCENARIOS):
        runs = []
        for seed in range(args.seed_start, args.seed_start+len(SEEDS)):
            trial_seed = seed+100*index
            contracts = fictional_contracts(seed=trial_seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            replay_models = {name: Comparison(model.history, initial_audit=model.audit, reliability_gate=True,
                                              pooled=True, trainer=model.trainer) for name, model in models.items()}
            rows = compare_windows(windows, window_allocations(windows, frozen), frozen, models=replay_models)
            runs.append({"seed": trial_seed, "scores": {name: summary(series, factor_field="hourly_factors")
                                                         for name, series in rows.items()}})
        output[scenario] = runs
        print("Completed", scenario, flush=True)
    groups = {**output, "all": [run for runs in output.values() for run in runs]}
    result = {scenario: {mode: {"median_pct": median(run["scores"][mode]["compounded_pct"] for run in runs),
                               "negative_years": sum(run["scores"][mode]["compounded_pct"] < 0 for run in runs),
                               "worst_hourly_drawdown_pct": max(run["scores"][mode]["hourly_drawdown_pct"] for run in runs)}
                         for mode in runs[0]["scores"]} for scenario, runs in groups.items()}
    save_report({"strategy": NEIGHBORS_MODE, "summary": result, "runs": output}, args.report)
    print(result, flush=True)


if __name__ == "__main__":
    main()
