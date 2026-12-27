"""Check virtual component robustness under alternate artificial price dynamics."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_coordinator_component_contribution import attribution, components
from scripts.audit_virtual_range_forecasts import stressed_moves
from scripts.audit_virtual_range_reversion import REVERSION
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_context_range_combination import irregular_summary
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_neighbors_validation import paired_results
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, JOINT_TREND_MODE, REPORT as PRIMARY_REPORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group of artificial years.")
    args = parser.parse_args()
    published = json.loads(PRIMARY_REPORT.read_bytes())
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    trainer = partial(train_neighbors, neighbors=20, context=True)
    new_model = partial(Comparison, pooled=True, reliability_gate=True, trainer=trainer)
    model = new_model()
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    history = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen,
                        historical=True, exit_candidates=partial(components, model, RangeComparison()))
    if not np.allclose([r["return_pct"] for r in history["joint"]],
                       [r["return_pct"] for r in published[JOINT_TREND_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Published virtual strategy differs from diagnostic replay")
    start = 1250501 if args.fresh else 1248501
    results = {}
    for label, bounds in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=bounds))
            for seed in range(start+index*100, start+index*100+4):
                contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                               generate_moves=generator, warmup_days=45)
                data = study_data(contracts)
                windows = [(data, None, *month) for month in periods(data[0], YEAR)]
                trial = new_model(model.history, initial_audit=model.audit)
                series = evaluator(windows, window_allocations(windows, frozen), frozen,
                                   exit_candidates=partial(components, trial, RangeComparison()))
                runs.append({"scenario": scenario, "seed": seed, "attribution": attribution(series)["total"],
                             "scores": {name: summary(rows, factor_field="hourly_factors") for name, rows in series.items()}})
            print("Completed", label, scenario, flush=True)
        results[label] = {"scores": irregular_summary(runs), "runs": runs,
                          "paired": {candidate: {metric: paired_results(runs, candidate, "current", metric)
                                                 for metric in ("compounded_pct", "hourly_drawdown_pct")}
                                     for candidate in ("context", "range", "joint")}}
        print(label, results[label]["scores"]["all"], flush=True)
    path = Path(".local/coordinator-reversion-stress-fresh.json" if args.fresh else ".local/coordinator-reversion-stress.json")
    save_report({"strategy": JOINT_TREND_MODE, "scope": "Fixed virtual components on artificial price paths",
                 "reversion_bounds": REVERSION, "artificial_movement_scale": 2.5, "results": results}, path)


if __name__ == "__main__":
    main()
