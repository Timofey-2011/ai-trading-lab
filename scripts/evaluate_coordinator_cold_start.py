"""Compare a fresh virtual analogue learner with one initialized from archived outcomes."""

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_coordinator_joint_calibration import collect, transition_moves
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_context_range_combination import irregular_summary
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_neighbors_validation import paired_results
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, JOINT_TREND_MODE, REPORT as PRIMARY_REPORT


def key(row):
    return row["leg"], row["utc"], row["pair_index"]


def forecast_comparison(warm, cold):
    warm_index = {key(row): row for row in warm}
    cold_index = {key(row): row for row in cold}
    if len(warm_index) != len(warm) or len(cold_index) != len(cold):
        raise ValueError("Duplicate virtual forecast identity")
    if not cold_index.keys() <= warm_index.keys():
        raise ValueError("Cold forecast has no corresponding warm shadow observation")
    result = {}
    for leg in ("trend", "breakout"):
        result[leg] = {}
        for quarter in range(1, 5):
            subset = [row for row in warm if row["leg"] == leg and
                      (datetime.fromtimestamp(row["utc"], UTC).month-1)//3+1 == quarter]
            pairs = [(row, cold_index[key(row)]) for row in subset if key(row) in cold_index]
            if any(left["win"] != right["win"] for left, right in pairs):
                raise ValueError("Shadow observation outcomes differ")
            result[leg][str(quarter)] = {
                "warm_count": len(subset), "cold_count": len(pairs),
                "warm_enabled": sum(row["filter_enabled"] for row in subset),
                "cold_enabled": sum(right["filter_enabled"] for _, right in pairs),
                "warm_brier_sum": sum((left["probability"]-left["win"])**2 for left, _ in pairs),
                "cold_brier_sum": sum((right["probability"]-right["win"])**2 for _, right in pairs),
            }
    return result


def grouped_forecasts(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run["scenario"]].append(run["forecasts"])
        groups["all"].append(run["forecasts"])
    output = {}
    for name, records in groups.items():
        output[name] = {}
        for leg in ("trend", "breakout"):
            output[name][leg] = {}
            for quarter in map(str, range(1, 5)):
                rows = [record[leg][quarter] for record in records]
                totals = {field: sum(row[field] for row in rows) for field in rows[0]}
                count = totals["cold_count"]
                totals["warm_brier_paired"] = totals["warm_brier_sum"]/count if count else None
                totals["cold_brier_paired"] = totals["cold_brier_sum"]/count if count else None
                output[name][leg][quarter] = totals
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group of artificial years.")
    parser.add_argument("--synthetic-prior", action="store_true", help="Also compare an independently generated artificial training archive.")
    args = parser.parse_args()
    published = json.loads(PRIMARY_REPORT.read_bytes())
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    trainer = partial(train_neighbors, neighbors=20, context=True)
    new_model = partial(Comparison, pooled=True, reliability_gate=True, trainer=trainer)
    model = new_model()
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    audit = []
    history = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen,
                        historical=True, exit_candidates=partial(collect, audit, model, RangeComparison()))
    if not np.allclose([r["return_pct"] for r in history["joint_trend"]],
                       [r["return_pct"] for r in published[JOINT_TREND_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Historical empty-learner replay does not match the published mode")
    diagnostics = []
    synthetic_diagnostics = []
    prior = new_model()
    if args.synthetic_prior:
        # Training years precede every test trajectory; the seed family is disjoint.
        for year, drifts in ((2028, (.03, 0., -.03, 0.)), (2029, (0., -.03, 0., .03)),
                             (2030, (-.03, .03, 0., -.03))):
            regimes = [("training", drift/730, .0022, 0.) for drift in drifts for _ in range(3)]
            contracts = fictional_contracts(seed=1221100+year, regimes=regimes, generate_moves=transition_moves,
                                           warmup_days=45, year=year)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], year)]
            evaluator(windows, window_allocations(windows, frozen), frozen,
                      exit_candidates=partial(collect, [], prior, RangeComparison()))
        print("Synthetic archive prepared", {leg: len(rows) for leg, rows in prior.history.items()}, flush=True)

    def replay(windows, allocations, frozen):
        warm = new_model(model.history, initial_audit=model.audit)
        cold = new_model()
        warm_records, cold_records = [], []
        warm_ranges, cold_ranges = RangeComparison(), RangeComparison()
        artificial = new_model(prior.history, initial_audit=prior.audit)
        artificial_records, artificial_ranges = [], RangeComparison()

        def compare(data, trend, breakout, first, last):
            left = collect(warm_records, warm, warm_ranges, data, trend, breakout, first, last)
            right = collect(cold_records, cold, cold_ranges, data, trend, breakout, first, last)
            result = {"warm": left["joint_trend"], "cold": right["joint_trend"], "current": left["current"]}
            if args.synthetic_prior:
                candidate = collect(artificial_records, artificial, artificial_ranges, data, trend, breakout, first, last)
                result["synthetic_prior"] = candidate["joint_trend"]
            return result

        results = evaluator(windows, allocations, frozen, exit_candidates=compare)
        diagnostics.append(forecast_comparison(warm_records, cold_records))
        if args.synthetic_prior:
            synthetic_diagnostics.append(forecast_comparison(warm_records, artificial_records))
        return results

    standard_first = 1218501 if args.fresh else 1216501
    irregular_first = 1219601 if args.fresh else 1217601
    if args.synthetic_prior:
        standard_first = 1225501 if args.fresh else 1223501
        irregular_first = 1226601 if args.fresh else 1224601
    standard = simulated(frozen, tuple(range(standard_first, standard_first+4)), evaluator=replay)
    for run, diagnostic in zip(standard, diagnostics, strict=True):
        run["forecasts"] = diagnostic
    if args.synthetic_prior:
        for run, diagnostic in zip(standard, synthetic_diagnostics, strict=True):
            run["synthetic_forecasts"] = diagnostic
    irregular = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(irregular_first+100*index, irregular_first+100*index+4):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            results = replay(windows, window_allocations(windows, frozen), frozen)
            irregular.append({"scenario": scenario, "seed": seed, "forecasts": diagnostics[-1],
                              "scores": {name: summary(series, factor_field="hourly_factors") for name, series in results.items()}})
            if args.synthetic_prior:
                irregular[-1]["synthetic_forecasts"] = synthetic_diagnostics[-1]
        print("Completed", scenario, flush=True)
    report = {"strategy": JOINT_TREND_MODE, "historical_empty_learner_matches_published": True,
              "scope": "Only analogue learner and its prior forecast audit are reset; fixed rules and synthetic candle warmup are shared.",
              "standard": aggregate(standard), "irregular": irregular_summary(irregular),
              "forecast_quality": {"standard": grouped_forecasts(standard), "irregular": grouped_forecasts(irregular)},
              "paired": {group: {metric: paired_results(runs, "cold", "warm", metric)
                                 for metric in ("compounded_pct", "hourly_drawdown_pct")}
                         for group, runs in (("standard", standard), ("irregular", irregular))},
              "standard_runs": standard, "irregular_runs": irregular}
    path = Path(".local/coordinator-cold-start-fresh.json" if args.fresh else ".local/coordinator-cold-start.json")
    if args.synthetic_prior:
        report["synthetic_training"] = {"years": [2028, 2029, 2030], "outcomes": {leg: len(rows) for leg, rows in prior.history.items()}}
        report["synthetic_forecast_quality"] = {group: grouped_forecasts([{**run, "forecasts": run["synthetic_forecasts"]} for run in runs])
                                              for group, runs in (("standard", standard), ("irregular", irregular))}
        report["synthetic_paired"] = {group: {metric: paired_results(runs, "synthetic_prior", "warm", metric)
                                              for metric in ("compounded_pct", "hourly_drawdown_pct")}
                                      for group, runs in (("standard", standard), ("irregular", irregular))}
        path = Path(".local/coordinator-synthetic-prior-fresh.json" if args.fresh else ".local/coordinator-synthetic-prior.json")
    save_report(report, path)
    for group in ("standard", "irregular"):
        print(group, report[group]["all"], flush=True)
        print(group, "trend forecasts", report["forecast_quality"][group]["all"]["trend"], flush=True)


if __name__ == "__main__":
    main()
