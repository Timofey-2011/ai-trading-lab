"""Evaluate distinct forecast targets on the fixed virtual coordinator's entries."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.audit_coordinator_forecast_quality import quality
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, describe
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_filtered_trend_forecast import forecast_features
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-forecast-targets.json")
HORIZONS = (24, 72)
TARGETS = ("net", "exit_direction", *(f"direction_{hours}h" for hours in HORIZONS))
MIN_TRAIN = 100


def collect_entries(rows, data, trend, breakout, first, last, *, horizons=None):
    horizons = HORIZONS if horizons is None else horizons
    market = data[0]
    results = []
    for role, plan, other in (("trend", trend, breakout), ("breakout", breakout, trend)):
        replay = settle(market, plan, first, last, fill_details=True)
        results.append(replay)
        offsets, pairs, features = describe(data, plan, other, first, last)
        raw_features = forecast_features(data, first-1+offsets, pairs)
        fills = {(row["entry_utc"], row["pair_index"]): row for row in replay["trade_log"]}
        for offset, pair, inputs, raw in zip(offsets, pairs, features, raw_features, strict=True):
            at = first + offset
            entered = int(market.times[at])
            deal = fills.get((entered, pair))
            if deal is None or not np.isfinite(inputs).all():
                continue
            closed = deal["exit_utc"]
            labels = {"net": (closed, deal["net_cents"] > 0),
                      "exit_direction": (closed, deal["price_pnl_cents"] > 0)}
            raw_labels = {}
            for hours in horizons:
                later = at + hours
                if later < len(market.times) and market.times[later] == entered + hours*3600:
                    movement = deal["direction"]*(market.opens[later, pair]-deal["entry_reference"])
                    labels[f"direction_{hours}h"] = (int(market.times[later]), bool(movement > 0))
                    if movement != 0:
                        raw_labels[f"direction_{hours}h"] = (int(market.times[later]), bool(movement*deal["direction"] > 0))
            rows.append({"utc": entered, "leg": role, "month_start": int(market.times[first]),
                         "features": np.r_[inputs, int(role == "breakout")], "labels": labels,
                         "raw_features": raw, "raw_labels": raw_labels,
                         "pair_index": int(pair), "exit_utc": int(closed),
                         "duration_hours": (closed-entered)/3600,
                         "absolute_move_pct": abs(100*(deal["exit_reference"]/deal["entry_reference"]-1)),
                         "direction": deal["direction"], "price_won": labels["exit_direction"][1],
                         "net_won": labels["net"][1]})
    return {BASE: tuple(results)}


def eligible_history(rows, target, now):
    return [row for row in rows if target in row["labels"] and row["utc"] < now
            and row["labels"][target][0] < now]


def forecast_models(x, y, query, sample_weight=None):
    scaler = StandardScaler().fit(x, sample_weight=sample_weight)
    logistic = LogisticRegression(max_iter=400)
    if "alpha" in logistic.get_params():
        logistic.set_params(alpha=10.)
    else:
        logistic.set_params(C=.1)
    logistic.fit(scaler.transform(x), y, sample_weight=sample_weight)
    forest = ExtraTreesClassifier(n_estimators=64, max_depth=3, min_samples_leaf=30,
                                  random_state=1098301, n_jobs=1).fit(x, y, sample_weight=sample_weight)
    return {"linear": logistic.predict_proba(scaler.transform(query))[:, 1],
            "shallow_trees": forest.predict_proba(query)[:, 1]}


def chronological_predictions(rows):
    by_month = defaultdict(list)
    for row in rows:
        by_month[row["month_start"]].append(row)
    audits = {target: {"linear": [], "shallow_trees": []} for target in TARGETS}
    for now, entries in sorted(by_month.items()):
        for target in TARGETS:
            historical = eligible_history(rows, target, now)
            available = [row for row in entries if target in row["labels"]]
            if len(historical) < MIN_TRAIN or not available:
                continue
            x = np.asarray([row["features"] for row in historical])
            y = np.asarray([row["labels"][target][1] for row in historical])
            if np.unique(y).size < 2:
                continue
            query = np.asarray([row["features"] for row in available])
            forecasts = forecast_models(x, y, query)
            for name, probabilities in forecasts.items():
                for row, probability in zip(available, probabilities, strict=True):
                    cohort = x[:, -1] == row["features"][-1]
                    baseline = float(y[cohort].mean()) if cohort.any() else float(y.mean())
                    audits[target][name].append({"utc": row["utc"], "leg": row["leg"], "trained": len(historical),
                                                 "probability": float(probability), "baseline_probability": baseline,
                                                 "win": bool(row["labels"][target][1])})
    return audits


def breakdown(rows):
    return {"count": len(rows), "net_positive": sum(row["net_won"] for row in rows),
            "direction_positive_at_exit": sum(row["price_won"] for row in rows),
            "net_losses_with_wrong_direction": sum(not row["net_won"] and not row["price_won"] for row in rows),
            "net_losses_with_correct_direction": sum(not row["net_won"] and row["price_won"] for row in rows)}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = []
    portfolio = evaluate(historical_windows(), allocations, frozen, historical=True,
                         band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                         exit_candidates=partial(collect_entries, rows))[BASE]
    audits = chronological_predictions(rows)
    cutoff = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
    summary = {target: {model: {leg: {"development": quality([r for r in results if r["utc"] < cutoff and r["leg"] == leg]),
                                     "later": quality([r for r in results if r["utc"] >= cutoff and r["leg"] == leg])}
                                for leg in ("trend", "breakout")} for model, results in methods.items()}
               for target, methods in audits.items()}
    causes = {leg: {"all": breakdown([r for r in rows if r["leg"] == leg]),
                    "later": breakdown([r for r in rows if r["leg"] == leg and r["utc"] >= cutoff])}
              for leg in ("trend", "breakout")}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "training": "monthly walk-forward; labels strictly before month start",
                 "historical_months": len(portfolio), "period": [portfolio[0]["month"], portfolio[-1]["month"]],
                 "entries": len(rows), "loss_causes": causes, "targets": summary}, REPORT)
    print("Loss causes", causes, flush=True)
    for target, models in summary.items():
        for name, legs in models.items():
            print(target, name, {leg: {key: round(result["later"][key], 4) for key in ("auc", "brier", "baseline_brier")}
                                 for leg, result in legs.items()}, flush=True)


if __name__ == "__main__":
    main()
