"""Falsification experiment on independent-increment artificial price paths."""

import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_final_comparison import compare_windows
from scripts.evaluate_coordinator_forecast_targets import collect_entries, forecast_models
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-negative-control.json")
SEEDS = tuple(range(1112101, 1112107))


def null_moves(rng, hours, month, drift, noise, *, shocks):
    # Conditional mean of each arithmetic price increment is zero, even when its variance changes.
    common = rng.normal(size=(hours, 1))
    local = rng.normal(size=(hours, 3))
    scale = np.where(rng.random((hours, 1)) < .025, 4., 1.) if shocks else np.ones((hours, 1))
    market_loading = np.array([1., 1.15, 1.3])
    idiosyncratic = np.array([.15, .55, .8])
    variance = (noise*scale)**2*(market_loading**2+idiosyncratic**2)
    increments = noise*scale*(common*market_loading+local*idiosyncratic)-variance/2
    return increments, np.zeros_like(increments)


def direction_test(history, entries):
    target = "direction_24h"
    train = [r for r in history if target in r["raw_labels"]]
    test = [r for r in entries if target in r["raw_labels"]]
    x = np.asarray([r["raw_features"] for r in train])
    y = np.asarray([r["raw_labels"][target][1] for r in train])
    probabilities = forecast_models(x, y, np.asarray([r["raw_features"] for r in test]))
    predicted = (probabilities["linear"]+probabilities["shallow_trees"])/2
    sides = np.asarray([r["direction"] for r in test])
    prediction = np.where(sides > 0, predicted, 1-predicted)
    outcomes = np.asarray([r["labels"][target][1] for r in test])
    return {"count": len(test), "model_brier": float(np.mean((prediction-outcomes)**2)),
            "neutral_brier": .25, "direction_win_rate": float(outcomes.mean())}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    allocations = published[ADAPTIVE_SHORT_MODE]["monthly"]
    history = []
    evaluate(historical_windows(), allocations, frozen, historical=True,
             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
             exit_candidates=partial(collect_entries, history))
    models = {name: Comparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20, context=context))
              for name, context in (("previous_neighbors", False), ("context_neighbors", True))}
    compare_windows(historical_windows(), allocations, frozen, models=models, historical=True)
    trials = []
    for label, shocks in (("gaussian", False), ("random_volatility_shocks", True)):
        for seed in SEEDS:
            scenario_seed = seed+100 if shocks else seed
            contracts = fictional_contracts(seed=scenario_seed, regimes=[(label, 0., .0022, 0.)]*12,
                                           generate_moves=partial(null_moves, shocks=shocks), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            weights = window_allocations(windows, frozen)
            replay_models = {name: Comparison(model.history, initial_audit=model.audit, reliability_gate=True,
                                              pooled=True, trainer=model.trainer) for name, model in models.items()}
            rows = compare_windows(windows, weights, frozen, models=replay_models)
            entries = []
            evaluate(windows, weights, frozen, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                     exit_candidates=partial(collect_entries, entries))
            trials.append({"scenario": label, "seed": scenario_seed, "direction": direction_test(history, entries),
                           "scores": {name: summary(series, factor_field="hourly_factors") for name, series in rows.items()}})
        print("Completed", label, flush=True)
    groups = {"all": trials, **{name: [r for r in trials if r["scenario"] == name] for name in ("gaussian", "random_volatility_shocks")}}
    result = {}
    for group, records in groups.items():
        result[group] = {name: {"median_pct": median(r["scores"][name]["compounded_pct"] for r in records),
                                "negative_years": sum(r["scores"][name]["compounded_pct"] < 0 for r in records),
                                "worst_hourly_drawdown_pct": max(r["scores"][name]["hourly_drawdown_pct"] for r in records)}
                         for name in records[0]["scores"]}
        count = sum(r["direction"]["count"] for r in records)
        result[group]["direction_probe"] = {"count": count, "neutral_brier": .25,
                                             "model_brier": sum(r["direction"]["model_brier"]*r["direction"]["count"] for r in records)/count}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "null_definition": "independent increments, zero conditional arithmetic drift, no funding",
                 "summary": result, "runs": trials}, REPORT)
    print(result, flush=True)


if __name__ == "__main__":
    main()
