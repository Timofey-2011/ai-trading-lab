"""Compare probability and expected-outcome objectives on fixed virtual signal observations."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_neighbors_validation import paired_results
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, BOTH_NEIGHBORS_MODE, BOTH_NEIGHBORS_FILTER, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-return-objective.json")
RULES = (BOTH_NEIGHBORS_FILTER, "both_return_10pct")


def diagnostics(audit, cutoff):
    output = {}
    for leg in ("trend", "breakout"):
        rows = [r for r in audit if r["utc"] >= cutoff and r["leg"] == leg and "expected_return_pct" in r]
        y = np.asarray([r["net_return_pct"] for r in rows])
        expected = np.asarray([r["expected_return_pct"] for r in rows])
        baseline = np.asarray([r["baseline_expected_return_pct"] for r in rows])
        if not len(rows):
            output[leg] = {"count": 0}
            continue
        correlations = {}
        for label, prediction in (("expected_return", expected), ("probability", np.asarray([r["probability"] for r in rows]))):
            correlations[label] = float(spearmanr(y, prediction).statistic) if np.std(y) > 0 and np.std(prediction) > 0 else None
        output[leg] = {"count": len(rows), "mae": float(np.mean(abs(y-expected))),
                       "baseline_mae": float(np.mean(abs(y-baseline))),
                       "mse": float(np.mean((y-expected)**2)), "baseline_mse": float(np.mean((y-baseline)**2)),
                       "rank_correlation": correlations}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second set of artificial years.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    model = Comparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20))
    rows = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen, historical=True,
                     exit_candidates=partial(model.replays, selected=RULES))
    if not np.allclose([r["return_pct"] for r in rows[BOTH_NEIGHBORS_FILTER]],
                       [r["return_pct"] for r in published[BOTH_NEIGHBORS_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Published primary differs from comparison")
    historical = {mode: {period: score(series, *span) for period, span in WINDOWS.items()} for mode, series in rows.items()}
    forecast_quality = diagnostics(model.audit, 1735689600)
    audits = []

    def replay(windows, allocations, frozen):
        trial = Comparison(model.history, initial_audit=model.audit, pooled=True, reliability_gate=True, trainer=model.trainer)
        result = evaluator(windows, allocations, frozen, exit_candidates=partial(trial.replays, selected=RULES))
        data, _, _, first, _ = windows[0]
        audits.append(diagnostics(trial.audit, int(data[0].times[first])))
        return result

    standard_first = 1130101 if args.fresh else 1128101
    irregular_first = 1131201 if args.fresh else 1129201
    standard = simulated(frozen, tuple(range(standard_first, standard_first+6)), evaluator=replay)
    irregular = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(irregular_first+100*index, irregular_first+100*index+6):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            outputs = replay(windows, window_allocations(windows, frozen), frozen)
            irregular.append({"scenario": scenario, "seed": seed, "scores": {name: summary(series, factor_field="hourly_factors")
                                                                            for name, series in outputs.items()}})
        print("Completed", scenario, flush=True)
    for trial, audit in zip([*standard, *irregular], audits, strict=True):
        trial["forecast_quality"] = audit
    irregular_summary = {name: {mode: {"median_pct": median(r["scores"][mode]["compounded_pct"] for r in runs),
                                      "negative_years": sum(r["scores"][mode]["compounded_pct"] < 0 for r in runs),
                                      "worst_hourly_drawdown_pct": max(r["scores"][mode]["hourly_drawdown_pct"] for r in runs)}
                                for mode in runs[0]["scores"]} for name, runs in {
                                    "all": irregular, **{scenario: [r for r in irregular if r["scenario"] == scenario] for scenario in SCENARIOS}}.items()}
    paired = {group: {metric: paired_results(runs, RULES[1], RULES[0], metric)
                      for metric in ("compounded_pct", "hourly_drawdown_pct")} for group, runs in (("standard", standard), ("irregular", irregular))}
    synthetic = aggregate(standard)
    report_path = Path(".local/coordinator-return-objective-fresh.json") if args.fresh else REPORT
    save_report({"strategy": BOTH_NEIGHBORS_MODE, "historical": historical, "forecast_quality": forecast_quality,
                 "standard": synthetic, "irregular": irregular_summary, "paired": paired,
                 "standard_runs": standard, "irregular_runs": irregular}, report_path)
    for name in (BASE, *RULES):
        print(name, round(historical[name]["full"]["annualized_pct"], 2), synthetic["all"][name], irregular_summary["all"][name], flush=True)
    print("Forecast quality", forecast_quality, flush=True)


if __name__ == "__main__":
    main()
