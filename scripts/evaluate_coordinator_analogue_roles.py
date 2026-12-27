"""Compare fixed analogue forecast coverage by agent role in the virtual lab."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import (
    ADAPTIVE_SHORT_MODE, NEIGHBORS_MODE, NEIGHBORS_FILTER, BOTH_NEIGHBORS_MODE, BOTH_NEIGHBORS_FILTER,
    REPORT as PRIMARY_REPORT,
)


REPORT = Path(".local/coordinator-analogue-roles.json")
RULES = (NEIGHBORS_FILTER, "breakout_probability_10pct", BOTH_NEIGHBORS_FILTER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use six new trajectories in each scenario family.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    model = Comparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20))
    rows = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen, historical=True,
                     exit_candidates=partial(model.replays, selected=RULES))
    if not np.allclose([r["return_pct"] for r in rows[NEIGHBORS_FILTER]],
                       [r["return_pct"] for r in published[NEIGHBORS_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Published primary differs from comparison")
    if BOTH_NEIGHBORS_MODE in published and not np.allclose([r["return_pct"] for r in rows[BOTH_NEIGHBORS_FILTER]],
                                                           [r["return_pct"] for r in published[BOTH_NEIGHBORS_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Published both-role primary differs from comparison")
    historical = {name: {period: score(series, *span) for period, span in WINDOWS.items()} for name, series in rows.items()}
    replay_model = Comparison(model.history, initial_audit=model.audit, pooled=True, reliability_gate=True, trainer=model.trainer)
    standard_seeds = tuple(range(1122101, 1122107)) if args.fresh else tuple(range(1120101, 1120105))
    irregular_start = 1123201 if args.fresh else 1121201
    count = 6 if args.fresh else 4
    standard = simulated(frozen, standard_seeds,
                         evaluator=partial(evaluator, exit_candidates=partial(replay_model.replays, selected=RULES)))
    irregular = {}
    for index, scenario in enumerate(SCENARIOS):
        runs = []
        for seed in range(irregular_start+100*index, irregular_start+100*index+count):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            trial = Comparison(model.history, initial_audit=model.audit, pooled=True, reliability_gate=True, trainer=model.trainer)
            outcomes = evaluator(windows, window_allocations(windows, frozen), frozen,
                                 exit_candidates=partial(trial.replays, selected=RULES))
            runs.append({"seed": seed, "scores": {name: summary(series, factor_field="hourly_factors") for name, series in outcomes.items()}})
        irregular[scenario] = runs
        print("Completed", scenario, flush=True)
    irregular_summary = {name: {mode: {"median_pct": median(r["scores"][mode]["compounded_pct"] for r in runs),
                                      "negative_years": sum(r["scores"][mode]["compounded_pct"] < 0 for r in runs),
                                      "worst_hourly_drawdown_pct": max(r["scores"][mode]["hourly_drawdown_pct"] for r in runs)}
                                for mode in runs[0]["scores"]} for name, runs in {
                                    **irregular, "all": [r for runs in irregular.values() for r in runs]}.items()}
    synthetic = aggregate(standard)
    report_path = Path(".local/coordinator-analogue-roles-fresh.json") if args.fresh else REPORT
    save_report({"strategy": BOTH_NEIGHBORS_MODE if args.fresh else NEIGHBORS_MODE, "historical": historical, "standard": synthetic,
                 "standard_runs": standard, "irregular": irregular_summary, "irregular_runs": irregular}, report_path)
    for name in (BASE, *RULES):
        print(name, round(historical[name]["full"]["annualized_pct"], 2), synthetic["all"][name], irregular_summary["all"][name], flush=True)


if __name__ == "__main__":
    main()
