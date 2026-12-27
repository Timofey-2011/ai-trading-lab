"""Compare fixed combinations of the virtual context and range models."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison as ContextComparison
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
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
from scripts.publish_primary_coordinator import (
    ADAPTIVE_SHORT_MODE, CONTEXT_TREND_MODE, NEIGHBORS_FILTER, RANGE_FILTER_MODE,
    REPORT as PRIMARY_REPORT,
)


REPORT = Path(".local/coordinator-context-range-combination.json")
MODES = (CONTEXT_TREND_MODE, RANGE_FILTER_MODE, "joint_both", "joint_breakout")
THRESHOLD_MODES = {"joint_both": "both_veto", "joint_90bp": "both_veto_90bp", "joint_120bp": "both_veto_120bp"}


def intersect_plans(first, second):
    """Both inputs may keep or zero portions of the same original signal."""
    if first.shape != second.shape or np.any((first != 0) & (second != 0) & (first != second)):
        raise ValueError("Incompatible virtual signal plans")
    return np.where(first == second, first, 0)


def replays(context, ranges, data, trend, breakout, first, last, *, thresholds=False, trend_study=False, fill_details=False):
    context_plans, range_plans = {}, {}
    context_results = context.replays(data, trend, breakout, first, last, selected=(NEIGHBORS_FILTER,),
                                      capture_plans=context_plans)
    selected_ranges = tuple(THRESHOLD_MODES.values()) if thresholds else ("both_veto", "breakout_veto")
    range_results = ranges.replays(data, trend, breakout, first, last, selected=selected_ranges,
                                  capture_plans=range_plans, fill_details=fill_details)
    result = {BASE: context_results[BASE], CONTEXT_TREND_MODE: context_results[NEIGHBORS_FILTER],
              RANGE_FILTER_MODE: range_results["both_veto"]}
    context_trend, _ = context_plans[NEIGHBORS_FILTER]
    execute = partial(settle, data[0], first=first, last=last, fill_details=fill_details)
    selected_joint = THRESHOLD_MODES if thresholds else {"joint_both": "both_veto"}
    for name, range_rule in selected_joint.items():
        range_trend, _ = range_plans[range_rule]
        result[name] = (execute(intersect_plans(context_trend, range_trend)), range_results[range_rule][1])
    if not thresholds:
        result["joint_breakout"] = (context_results[NEIGHBORS_FILTER][0], range_results["breakout_veto"][1])
    if trend_study:
        result["joint_trend"] = (result["joint_both"][0], context_results[NEIGHBORS_FILTER][1])
    return result


def irregular_summary(runs):
    groups = {"all": runs, **{name: [r for r in runs if r["scenario"] == name] for name in SCENARIOS}}
    return {group: {mode: {"median_pct": median(r["scores"][mode]["compounded_pct"] for r in selected),
                           "negative_years": sum(r["scores"][mode]["compounded_pct"] < 0 for r in selected),
                           "worst_hourly_drawdown_pct": max(r["scores"][mode]["hourly_drawdown_pct"] for r in selected)}
                    for mode in selected[0]["scores"]} for group, selected in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use the second independent group of artificial years.")
    parser.add_argument("--thresholds", action="store_true", help="Compare the existing range confidence levels on new scenarios.")
    parser.add_argument("--trend-study", action="store_true", help="Compare a trend-only combination identified by the attribution audit.")
    args = parser.parse_args()
    if args.thresholds and args.trend_study:
        parser.error("Select one experiment at a time")
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    trainer = partial(train_neighbors, neighbors=20, context=True)
    context = ContextComparison(pooled=True, reliability_gate=True, trainer=trainer)
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    history = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen, historical=True,
                        exit_candidates=partial(replays, context, RangeComparison(), thresholds=args.thresholds, trend_study=args.trend_study))
    for mode in (CONTEXT_TREND_MODE, RANGE_FILTER_MODE):
        if not np.allclose([r["return_pct"] for r in history[mode]],
                           [r["return_pct"] for r in published[mode]["monthly"]], atol=1e-9, rtol=0):
            raise ValueError(f"Published {mode} differs from comparison")
    historical = {mode: {period: score(series, *span) for period, span in WINDOWS.items()} for mode, series in history.items()}

    def replay(windows, allocations, frozen):
        trial = ContextComparison(context.history, initial_audit=context.audit, pooled=True,
                                  reliability_gate=True, trainer=trainer)
        return evaluator(windows, allocations, frozen, exit_candidates=partial(replays, trial, RangeComparison(), thresholds=args.thresholds,
                                                                                trend_study=args.trend_study))

    count = 6 if args.fresh else 4
    standard_first = 1150101 if args.fresh else 1148101
    irregular_first = 1151201 if args.fresh else 1149201
    if args.thresholds:
        standard_first = 1155101 if args.fresh else 1153101
        irregular_first = 1156201 if args.fresh else 1154201
    if args.trend_study:
        standard_first = 1160101 if args.fresh else 1158101
        irregular_first = 1161201 if args.fresh else 1159201
    standard = simulated(frozen, tuple(range(standard_first, standard_first+count)), evaluator=replay)
    irregular = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(irregular_first+100*index, irregular_first+100*index+count):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            outcomes = replay(windows, window_allocations(windows, frozen), frozen)
            irregular.append({"scenario": scenario, "seed": seed, "scores": {mode: summary(series, factor_field="hourly_factors")
                                                                            for mode, series in outcomes.items()}})
        print("Completed", scenario, flush=True)
    synthetic = aggregate(standard)
    irregular_stats = irregular_summary(irregular)
    modes = (CONTEXT_TREND_MODE, RANGE_FILTER_MODE, *THRESHOLD_MODES) if args.thresholds else MODES
    if args.trend_study:
        modes = (*modes, "joint_trend")
    paired = {group: {mode: {metric: paired_results(runs, mode, CONTEXT_TREND_MODE, metric)
                             for metric in ("compounded_pct", "hourly_drawdown_pct")} for mode in modes[1:]}
              for group, runs in (("standard", standard), ("irregular", irregular))}
    report = {"strategy": CONTEXT_TREND_MODE, "history": historical, "standard": synthetic,
              "irregular": irregular_stats, "paired": paired, "standard_runs": standard, "irregular_runs": irregular}
    report_path = Path(".local/coordinator-context-range-combination-fresh.json") if args.fresh else REPORT
    if args.thresholds:
        report_path = Path(".local/coordinator-context-range-thresholds-fresh.json" if args.fresh else ".local/coordinator-context-range-thresholds.json")
        report["paired_against_joint"] = {group: {mode: {metric: paired_results(runs, mode, "joint_both", metric)
                                                         for metric in ("compounded_pct", "hourly_drawdown_pct")}
                                                   for mode in ("joint_90bp", "joint_120bp")}
                                          for group, runs in (("standard", standard), ("irregular", irregular))}
    if args.trend_study:
        report_path = Path(".local/coordinator-context-range-role-study-fresh.json" if args.fresh else ".local/coordinator-context-range-role-study.json")
        report["paired_against_joint"] = {group: {"joint_trend": {metric: paired_results(runs, "joint_trend", "joint_both", metric)
                                                                 for metric in ("compounded_pct", "hourly_drawdown_pct")}}
                                          for group, runs in (("standard", standard), ("irregular", irregular))}
    save_report(report, report_path)
    for mode in modes:
        print(mode, round(historical[mode]["full"]["annualized_pct"], 2), synthetic["all"][mode],
              irregular_stats["all"][mode], flush=True)


if __name__ == "__main__":
    main()
