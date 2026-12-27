"""Check sample-size sensitivity of the primary virtual joint-trend forecast."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison, calibration
from scripts.evaluate_coordinator_context_range_combination import intersect_plans, irregular_summary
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
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, JOINT_TREND_MODE, NEIGHBORS_FILTER, RANGE_FILTER_RULE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-joint-neighbor-count.json")
COUNTS = (20, 40, 60)
CONTROL = "neighbors20"


def train_ensemble(history, now, examples, *, pooled=False, half_life_days=None):
    forecasts = [train_neighbors(history, now, examples, neighbors=count, context=True,
                                 pooled=pooled, half_life_days=half_life_days) for count in COUNTS]
    first, trained, base_rate = forecasts[0]
    if not first:
        return first, trained, base_rate
    result = {key: tuple(np.mean([forecast[0][key][index] for forecast in forecasts], axis=0)
                         for index in (0, 1)) for key in first}
    return result, trained, base_rate


def make_models(initial=None, *, ensemble=False):
    result = {}
    trainers = {f"neighbors{count}": partial(train_neighbors, neighbors=count, context=True) for count in COUNTS}
    if ensemble:
        trainers = {CONTROL: trainers[CONTROL], "ensemble": train_ensemble}
    for name, trainer in trainers.items():
        history = initial[name].history if initial is not None else None
        audit = initial[name].audit if initial is not None else None
        result[name] = Comparison(history, initial_audit=audit, pooled=True, reliability_gate=True,
                                  trainer=trainer)
    return result


def replays(models, ranges, data, trend, breakout, first, last):
    range_plans = {}
    ranges.replays(data, trend, breakout, first, last, selected=(RANGE_FILTER_RULE,), capture_plans=range_plans)
    range_trend = range_plans[RANGE_FILTER_RULE][0]
    result = {}
    for name, model in models.items():
        context_plans = {}
        outcomes = model.replays(data, trend, breakout, first, last, selected=(NEIGHBORS_FILTER,), capture_plans=context_plans)
        result[BASE] = outcomes[BASE]
        joint = intersect_plans(context_plans[NEIGHBORS_FILTER][0], range_trend)
        result[name] = (settle(data[0], joint, first, last), outcomes[NEIGHBORS_FILTER][1])
    return result


def forecast_quality(models, cutoff):
    result = {}
    for name, model in models.items():
        recent = [row for row in model.audit if row["utc"] >= cutoff and row["leg"] == "trend"]
        result[name] = {**(calibration(recent, cutoff) if recent else {"count": 0}),
                        "trust_enabled": sum(row["filter_enabled"] for row in recent)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use the second independent group of artificial years.")
    parser.add_argument("--ensemble", action="store_true", help="Compare the uniform average of the fixed analogue forecasts.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    models = make_models(ensemble=args.ensemble)
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    history = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen, historical=True,
                        exit_candidates=partial(replays, models, RangeComparison()))
    if not np.allclose([r["return_pct"] for r in history[CONTROL]],
                       [r["return_pct"] for r in published[JOINT_TREND_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Published joint trend mode differs from comparison")
    historical = {name: {period: score(series, *span) for period, span in WINDOWS.items()} for name, series in history.items()}
    quality = forecast_quality(models, 1735689600)
    audits = []

    def replay(windows, allocations, frozen):
        trial = make_models(models, ensemble=args.ensemble)
        result = evaluator(windows, allocations, frozen, exit_candidates=partial(replays, trial, RangeComparison()))
        data, _, _, first, _ = windows[0]
        audits.append(forecast_quality(trial, int(data[0].times[first])))
        return result

    standard_first = 1165101 if args.fresh else 1163101
    irregular_first = 1166201 if args.fresh else 1164201
    if args.ensemble:
        standard_first = 1170101 if args.fresh else 1168101
        irregular_first = 1171201 if args.fresh else 1169201
    standard = simulated(frozen, tuple(range(standard_first, standard_first+6)), evaluator=replay)
    irregular = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(irregular_first+100*index, irregular_first+100*index+6):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            results = replay(windows, window_allocations(windows, frozen), frozen)
            irregular.append({"scenario": scenario, "seed": seed, "scores": {name: summary(series, factor_field="hourly_factors")
                                                                            for name, series in results.items()}})
        print("Completed", scenario, flush=True)
    for trial, audit in zip([*standard, *irregular], audits, strict=True):
        trial["forecast_quality"] = audit
    synthetic = aggregate(standard)
    irregular_stats = irregular_summary(irregular)
    paired = {group: {name: {metric: paired_results(runs, name, CONTROL, metric)
                             for metric in ("compounded_pct", "hourly_drawdown_pct")} for name in models if name != CONTROL}
              for group, runs in (("standard", standard), ("irregular", irregular))}
    report_path = Path(".local/coordinator-joint-neighbor-count-fresh.json") if args.fresh else REPORT
    if args.ensemble:
        report_path = Path(".local/coordinator-joint-neighbor-ensemble-fresh.json" if args.fresh else ".local/coordinator-joint-neighbor-ensemble.json")
    save_report({"strategy": JOINT_TREND_MODE, "historical": historical, "forecast_quality": quality,
                 "standard": synthetic, "irregular": irregular_stats, "paired": paired,
                 "standard_runs": standard, "irregular_runs": irregular}, report_path)
    for name in models:
        print(name, round(historical[name]["full"]["annualized_pct"], 2), synthetic["all"][name], irregular_stats["all"][name], flush=True)


if __name__ == "__main__":
    main()
