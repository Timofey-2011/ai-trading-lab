"""Test whether a forecast earns permission to filter future virtual entries."""

import json
from functools import partial
from pathlib import Path

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, RULES, Comparison, calibration
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_coordinator_trade_flow import FlowFeatures, acquire
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-model-reliability.json")


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    windows = list(historical_windows())
    index, coverage = acquire(windows)
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    experiments = {}
    for label, features in (("candles", None), ("trade_flow", FlowFeatures(index))):
        model = Comparison(extra_features=features, reliability_gate=True)
        rows = evaluator(windows, allocations, frozen, historical=True, exit_candidates=model.replays)
        scores = {key: {period: score(series, *span) for period, span in WINDOWS.items()} for key, series in rows.items()}
        selected = sorted(RULES, key=lambda rule: scores[rule]["development"]["annualized_pct"], reverse=True)[:3]
        for key in (BASE, *selected):
            print(label, key, [(period, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2))
                              for period, result in scores[key].items()], flush=True)
        later = [row for row in model.audit if row["utc"] >= 1735689600]
        experiments[label] = {"selected": selected, "history": scores, "calibration": calibration(model.audit, 1735689600),
                              "later_enabled": sum(row["filter_enabled"] for row in later), "later_predictions": len(later)}
        if label == "candles":
            # The historical trained features exist for fictional years only in the candle model.
            candidate = Comparison(model.history, reliability_gate=True, initial_audit=model.audit)
            runs = simulated(frozen, tuple(range(1058901, 1058907)),
                             evaluator=partial(evaluator, exit_candidates=partial(candidate.replays, selected=selected)))
            experiments[label].update(synthetic=aggregate(runs), synthetic_runs=runs)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "archive_coverage": coverage, "experiments": experiments}, REPORT)


if __name__ == "__main__":
    main()
