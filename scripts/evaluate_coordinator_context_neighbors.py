"""Compare a fixed virtual-trade forecast with context-weighted analogues."""

import json
from functools import partial
from pathlib import Path

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison, calibration
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-context-neighbors.json")
FILTER = "trend_probability_10pct"
SEEDS = tuple(range(1083101, 1083104))


def comparison_results(models, data, trend, breakout, first, last):
    results = {}
    for name, model in models.items():
        outcomes = model.replays(data, trend, breakout, first, last, selected=(FILTER,))
        results[BASE] = outcomes[BASE]
        results[name] = outcomes[FILTER]
    return results


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    models = {name: Comparison(pooled=True, reliability_gate=True,
                               trainer=partial(train_neighbors, neighbors=20, context=context))
              for name, context in (("previous_neighbors", False), ("context_neighbors", True))}
    rows = evaluator(historical_windows(), allocations, frozen, historical=True,
                     exit_candidates=partial(comparison_results, models))
    historical = {name: {period: score(series, *span) for period, span in WINDOWS.items()}
                  for name, series in rows.items()}
    quality = {name: {"all": calibration(model.audit, 0), "later": calibration(model.audit, 1735689600),
                      **{leg: calibration([row for row in model.audit if row["leg"] == leg], 1735689600)
                         for leg in ("trend", "breakout")}}
               for name, model in models.items()}
    print("Historical", {name: {period: round(result["annualized_pct"], 2) for period, result in periods.items()}
                         for name, periods in historical.items()}, flush=True)
    print("Calibration", quality, flush=True)
    replay_models = {name: Comparison(model.history, initial_audit=model.audit, reliability_gate=True,
                                      pooled=True, trainer=model.trainer) for name, model in models.items()}
    runs = simulated(frozen, SEEDS,
                     evaluator=partial(evaluator, exit_candidates=partial(comparison_results, replay_models)))
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "fixed_filter": FILTER, "historical": historical,
                 "calibration": quality, "synthetic": aggregate(runs), "synthetic_runs": runs}, REPORT)


if __name__ == "__main__":
    main()
