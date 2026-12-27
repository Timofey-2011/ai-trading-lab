"""Test denser directional supervision on the same held-out virtual entries."""

import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_coordinator_forecast_quality import quality
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_targets import (
    HORIZONS, MIN_TRAIN, collect_entries, eligible_history, forecast_models,
)
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_filtered_trend_forecast import forecast_features
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-dense-forecasts.json")
CUTOFF = 1735689600


def collect(entries, daily, data, trend, breakout, first, last):
    market = data[0]
    # One UTC midnight observation per instrument. The preceding candle supplies the features.
    indices = np.flatnonzero(market.times[first:last] % 86400 == 0) + first
    at = np.repeat(indices, market.opens.shape[1])
    pairs = np.tile(np.arange(market.opens.shape[1]), len(indices))
    features = forecast_features(data, at-1, pairs)
    for index, pair, inputs in zip(at, pairs, features, strict=True):
        if not np.isfinite(inputs).all():
            continue
        now = int(market.times[index])
        labels = {}
        for horizon in HORIZONS:
            later = index+horizon
            if later >= len(market.times) or market.times[later] != now+horizon*3600:
                continue
            movement = market.opens[later, pair]-market.opens[index, pair]
            if movement != 0:
                labels[f"direction_{horizon}h"] = (int(market.times[later]), bool(movement > 0))
        daily.append({"utc": now, "features": inputs, "labels": labels})
    return collect_entries(entries, data, trend, breakout, first, last)


def run_predictions(entries, daily):
    sparse = [{"utc": row["utc"], "features": row["raw_features"], "labels": row["raw_labels"]}
              for row in entries]
    pools = {"entry_examples": sparse, "daily_examples": daily}
    months = defaultdict(list)
    for row in entries:
        months[row["month_start"]].append(row)
    results = {}
    for now, current in sorted(months.items()):
        for horizon in HORIZONS:
            target = f"direction_{horizon}h"
            prior = eligible_history(entries, target, now)
            selected = [row for row in current if target in row["raw_labels"]]
            # Compare exactly the same predictions; both training pools must be ready.
            training = {name: eligible_history(rows, target, now) for name, rows in pools.items()}
            if not selected or min(map(len, training.values())) < MIN_TRAIN:
                continue
            query = np.asarray([row["raw_features"] for row in selected])
            baseline = {leg: np.mean([r["labels"][target][1] for r in prior if r["leg"] == leg])
                        for leg in ("trend", "breakout")}
            if not all(np.isfinite(rate) for rate in baseline.values()):
                continue
            if any(len({row["labels"][target][1] for row in history}) < 2 for history in training.values()):
                continue
            for pool_name, history in training.items():
                x = np.asarray([row["features"] for row in history])
                y = np.asarray([row["labels"][target][1] for row in history])
                for model, probabilities in forecast_models(x, y, query).items():
                    audit = results.setdefault(target, {}).setdefault(f"{pool_name}_{model}", [])
                    for row, up in zip(selected, probabilities, strict=True):
                        audit.append({"utc": row["utc"], "leg": row["leg"], "trained": len(history),
                                      "win": bool(row["labels"][target][1]),
                                      "probability": float(up if row["direction"] > 0 else 1-up),
                                      "baseline_probability": float(baseline[row["leg"]])})
    return results


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    entries, daily = [], []
    portfolio = evaluate(historical_windows(), allocations, frozen, historical=True,
                         band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                         exit_candidates=partial(collect, entries, daily))[BASE]
    forecasts = run_predictions(entries, daily)
    report = {}
    for target, models in forecasts.items():
        report[target] = {}
        for name, audit in models.items():
            report[target][name] = {}
            for leg in ("trend", "breakout"):
                development = [r for r in audit if r["utc"] < CUTOFF and r["leg"] == leg]
                later = [r for r in audit if r["utc"] >= CUTOFF and r["leg"] == leg]
                report[target][name][leg] = {"development": quality(development), "later": quality(later),
                                             "median_late_training_size": float(np.median([r["trained"] for r in later]))}
            print(target, name, {leg: {key: round(scores["later"][key], 4) for key in ("auc", "brier", "baseline_brier")}
                                 for leg, scores in report[target][name].items()}, flush=True)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "period": [portfolio[0]["month"], portfolio[-1]["month"]],
                 "entry_count": len(entries), "daily_count": len(daily), "targets": report}, REPORT)


if __name__ == "__main__":
    main()
