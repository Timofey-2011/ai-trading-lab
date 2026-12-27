"""Independent paired validation of the previously frozen virtual-trade models."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison, calibration
from scripts.evaluate_coordinator_context_neighbors import comparison_results
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-neighbors-validation.json")
SEEDS = tuple(range(1094101, 1094109))


def paired_results(runs, candidate, reference, metric, *, trials=5000):
    groups = {}
    for row in runs:
        scores = row["scores"]
        difference = scores[candidate][metric] - scores[reference][metric]
        groups.setdefault(row["scenario"], []).append(difference)
    changes = np.concatenate(list(groups.values()))
    generator = np.random.default_rng(1094000)
    # Resample paired differences separately within each scenario family.
    samples = np.concatenate([generator.choice(values, size=(trials, len(values)), replace=True)
                              for values in groups.values()], axis=1)
    return {"count": len(changes), "mean_difference_pp": float(changes.mean()),
            "median_difference_pp": float(np.median(changes)),
            "bootstrap_95_mean_pp": np.quantile(samples.mean(axis=1), [.025, .975]).tolist(),
            "higher": int((changes > 1e-9).sum()), "lower": int((changes < -1e-9).sum()),
            "equal": int((abs(changes) <= 1e-9).sum()),
            "scenario_mean_pp": {name: float(np.mean(values)) for name, values in groups.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--fresh", action="store_true", help="Use six new trajectories per scenario family.")
    parser.add_argument("--seed-start", type=int, help="Run a reproducible independent group of six seeds per scenario.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    models = {name: Comparison(pooled=True, reliability_gate=True,
                               trainer=partial(train_neighbors, neighbors=20, context=context))
              for name, context in (("previous_neighbors", False), ("context_neighbors", True))}
    evaluator(historical_windows(), allocations, frozen, historical=True,
              exit_candidates=partial(comparison_results, models))
    forecast_quality = {}
    for name, model in models.items():
        forecast_quality[name] = {}
        for leg in ("trend", "breakout"):
            late = [row for row in model.audit if row["leg"] == leg and row["utc"] >= 1735689600]
            forecast_quality[name][leg] = {"all": calibration(late, 0), "filter_enabled":
                                           sum(row["filter_enabled"] for row in late)}
    replay_models = {name: Comparison(model.history, initial_audit=model.audit, reliability_gate=True,
                                      pooled=True, trainer=model.trainer) for name, model in models.items()}
    seeds = tuple(range(args.seed_start, args.seed_start+6)) if args.seed_start is not None else tuple(range(1118101, 1118107)) if args.fresh else SEEDS
    runs = simulated(frozen, seeds,
                     evaluator=partial(evaluator, exit_candidates=partial(comparison_results, replay_models)))
    pairs = (("previous_neighbors", BASE), ("context_neighbors", BASE),
             ("context_neighbors", "previous_neighbors"))
    comparisons = {f"{candidate}_vs_{reference}": {
        metric: paired_results(runs, candidate, reference, metric)
        for metric in ("compounded_pct", "hourly_drawdown_pct")}
        for candidate, reference in pairs}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "seed_count_per_scenario": len(seeds),
                 "forecast_quality": forecast_quality, "synthetic": aggregate(runs),
                 "paired_comparisons": comparisons, "synthetic_runs": runs}, args.report)
    for name, comparison in comparisons.items():
        print(name, comparison, flush=True)


if __name__ == "__main__":
    main()
