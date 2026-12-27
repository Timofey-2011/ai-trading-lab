"""Attribute virtual portfolio results to fixed rules and two forecast components."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_context_range_combination import intersect_plans, irregular_summary
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_memory_cutoff import grouped_results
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
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import (ADAPTIVE_SHORT_MODE, JOINT_TREND_MODE, NEIGHBORS_FILTER,
                                                 RANGE_FILTER_RULE, REPORT as PRIMARY_REPORT)


def components(model, ranges, data, trend, breakout, first, last):
    context_plans, range_plans = {}, {}
    context = model.replays(data, trend, breakout, first, last, selected=(NEIGHBORS_FILTER,), capture_plans=context_plans)
    range_result = ranges.replays(data, trend, breakout, first, last, selected=(RANGE_FILTER_RULE,), capture_plans=range_plans)
    base = context["current"]
    context_trend = context_plans[NEIGHBORS_FILTER][0]
    range_trend = range_plans[RANGE_FILTER_RULE][0]
    joint = settle(data[0], intersect_plans(context_trend, range_trend), first, last)
    return {"current": base, "context": context[NEIGHBORS_FILTER],
            "range": (range_result[RANGE_FILTER_RULE][0], base[1]), "joint": (joint, base[1])}


def attribution(series):
    rows = []
    for base, context, ranges, joint in zip(*(series[name] for name in ("current", "context", "range", "joint")), strict=True):
        if len({base["month"], context["month"], ranges["month"], joint["month"]}) != 1:
            raise ValueError("Month mismatch between virtual components")
        baseline = base["return_pct"]
        context_delta = context["return_pct"]-baseline
        range_delta = ranges["return_pct"]-baseline
        total_delta = joint["return_pct"]-baseline
        rows.append({"month": base["month"], "context_pp": context_delta, "range_pp": range_delta,
                     "interaction_pp": total_delta-context_delta-range_delta, "joint_pp": total_delta})
    return {"monthly": rows, "total": {field: sum(row[field] for row in rows)
                                      for field in ("context_pp", "range_pp", "interaction_pp", "joint_pp")}}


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
    expected = published[JOINT_TREND_MODE]["monthly"]
    if not np.allclose([r["return_pct"] for r in history["joint"]], [r["return_pct"] for r in expected], atol=1e-9, rtol=0):
        raise ValueError("Virtual component analysis differs from the published strategy")
    later = {name: [row for row in values if row["month"] >= "2024-01"] for name, values in history.items()}
    totals = []

    def replay(windows, allocations, frozen):
        trial = new_model(model.history, initial_audit=model.audit)
        result = evaluator(windows, allocations, frozen, exit_candidates=partial(components, trial, RangeComparison()))
        totals.append(attribution(result)["total"])
        return result

    standard_first = 1230501 if args.fresh else 1228501
    irregular_first = 1231601 if args.fresh else 1229601
    standard = simulated(frozen, tuple(range(standard_first, standard_first+4)), evaluator=replay)
    for run, diagnostic in zip(standard, totals, strict=True):
        run["attribution"] = diagnostic
    irregular = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(irregular_first+100*index, irregular_first+100*index+4):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            results = replay(windows, window_allocations(windows, frozen), frozen)
            irregular.append({"scenario": scenario, "seed": seed, "attribution": totals[-1],
                              "scores": {name: summary(series, factor_field="hourly_factors") for name, series in results.items()}})
        print("Completed", scenario, flush=True)
    report = {"strategy": JOINT_TREND_MODE, "historical": {name: summary(rows, factor_field="hourly_factors") for name, rows in history.items()},
              "historical_years": {name: grouped_results(rows) for name, rows in history.items()},
              "historical_attribution": attribution(history), "later_attribution": attribution(later),
              "standard": aggregate(standard), "irregular": irregular_summary(irregular),
              "paired": {group: {candidate: {metric: paired_results(runs, candidate, "current", metric)
                                             for metric in ("compounded_pct", "hourly_drawdown_pct")}
                                 for candidate in ("context", "range", "joint")}
                         for group, runs in (("standard", standard), ("irregular", irregular))},
              "standard_runs": standard, "irregular_runs": irregular}
    path = Path(".local/coordinator-component-contribution-fresh.json" if args.fresh else ".local/coordinator-component-contribution.json")
    save_report(report, path)
    print("Historical", {name: round(values["compounded_pct"], 2) for name, values in report["historical"].items()}, flush=True)
    for group in ("standard", "irregular"):
        print(group, report[group]["all"], flush=True)


if __name__ == "__main__":
    main()
