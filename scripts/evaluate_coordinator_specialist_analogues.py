"""Compare pooled and specialist virtual analogue forecasts with fixed parameters."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison, calibration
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


REPORT = Path(".local/coordinator-specialist-analogues.json")
MODELS = {"primary": (True, False), "context": (True, True), "specialists": (False, False)}


def replays(models, data, trend, breakout, first, last):
    result = {}
    for name, model in models.items():
        outcomes = model.replays(data, trend, breakout, first, last, selected=(BOTH_NEIGHBORS_FILTER,))
        result[BASE] = outcomes[BASE]
        result[name] = outcomes[BOTH_NEIGHBORS_FILTER]
    return result


def train_mixed(history, now, examples, *, pooled=False, half_life_days=None):
    if not pooled:
        raise ValueError("Mixed analogue forecasts require role information")
    if not len(examples) or examples[0, -1] == 1:
        return train_neighbors(history, now, examples, neighbors=20, context=True, pooled=True)
    same = [(closed, inputs[:-1], outcome) for closed, inputs, outcome in history if inputs[-1] == 0]
    return train_neighbors(same, now, examples[:, :-1], neighbors=20, pooled=False)


def make_models(initial=None, *, mixed=False):
    trainers = {name: (pooled, partial(train_neighbors, neighbors=20, context=context))
                for name, (pooled, context) in MODELS.items()}
    if mixed:
        trainers = {"primary": trainers["primary"], "mixed": (True, train_mixed)}
    return {name: Comparison(initial[name].history if initial is not None else None,
                             initial_audit=initial[name].audit if initial is not None else None,
                             pooled=pooled, reliability_gate=True, trainer=trainer)
            for name, (pooled, trainer) in trainers.items()}


def quality(models, cutoff):
    output = {}
    for name, model in models.items():
        output[name] = {}
        for leg in ("trend", "breakout"):
            rows = [r for r in model.audit if r["leg"] == leg and r["utc"] >= cutoff]
            output[name][leg] = {**(calibration(rows, cutoff) if rows else {"count": 0}),
                                 "trust_enabled": sum(r["filter_enabled"] for r in rows)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="Test the combined specialist/context hypothesis on new trajectories.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    models = make_models(mixed=args.mixed)
    history = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen, historical=True,
                        exit_candidates=partial(replays, models))
    if not np.allclose([r["return_pct"] for r in history["primary"]],
                       [r["return_pct"] for r in published[BOTH_NEIGHBORS_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Published primary differs from comparison")
    historical = {name: {period: score(series, *span) for period, span in WINDOWS.items()} for name, series in history.items()}
    forecast_quality = quality(models, 1735689600)
    audits = []

    def replay(windows, allocations, frozen):
        trial = make_models(models, mixed=args.mixed)
        result = evaluator(windows, allocations, frozen, exit_candidates=partial(replays, trial))
        data, _, _, first, _ = windows[0]
        start = int(data[0].times[first])
        audits.append(quality(trial, start))
        return result

    standard_seeds = tuple(range(1126101, 1126105)) if args.mixed else tuple(range(1124101, 1124107))
    irregular_first = 1127201 if args.mixed else 1125201
    count = 4 if args.mixed else 6
    standard = simulated(frozen, standard_seeds, evaluator=replay)
    irregular = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(irregular_first+100*index, irregular_first+100*index+count):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            rows = replay(windows, window_allocations(windows, frozen), frozen)
            irregular.append({"scenario": scenario, "seed": seed, "scores": {name: summary(series, factor_field="hourly_factors")
                                                                            for name, series in rows.items()}})
        print("Completed", scenario, flush=True)
    for trial, audit in zip([*standard, *irregular], audits, strict=True):
        trial["forecast_quality"] = audit
    irregular_summary = {name: {mode: {"median_pct": median(r["scores"][mode]["compounded_pct"] for r in runs),
                                      "negative_years": sum(r["scores"][mode]["compounded_pct"] < 0 for r in runs),
                                      "worst_hourly_drawdown_pct": max(r["scores"][mode]["hourly_drawdown_pct"] for r in runs)}
                                for mode in runs[0]["scores"]} for name, runs in {
                                    "all": irregular, **{scenario: [r for r in irregular if r["scenario"] == scenario] for scenario in SCENARIOS}}.items()}
    paired = {group: {name: {metric: paired_results(runs, name, "primary", metric)
                             for metric in ("compounded_pct", "hourly_drawdown_pct")} for name in models if name != "primary"}
              for group, runs in (("standard", standard), ("irregular", irregular))}
    synthetic = aggregate(standard)
    report_path = Path(".local/coordinator-mixed-analogues.json") if args.mixed else REPORT
    save_report({"strategy": BOTH_NEIGHBORS_MODE, "historical": historical, "forecast_quality": forecast_quality,
                 "standard": synthetic, "irregular": irregular_summary, "paired": paired,
                 "standard_runs": standard, "irregular_runs": irregular}, report_path)
    for name in models:
        print(name, round(historical[name]["full"]["annualized_pct"], 2), synthetic["all"][name], irregular_summary["all"][name], flush=True)


if __name__ == "__main__":
    main()
