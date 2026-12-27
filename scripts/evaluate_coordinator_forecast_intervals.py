"""Evaluate rolling prediction intervals for virtual trade outcomes."""

import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_targets import collect_entries, eligible_history
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate, simulated
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-forecast-intervals.json")
CUTOFF = 1735689600
TARGETS = ("duration_hours", "absolute_move_pct")
COVERAGE = .8


def calibration_radius(records, now, limit=120):
    completed = sorted((row for row in records if row["exit_utc"] < now), key=lambda row: row["exit_utc"])[-limit:]
    if len(completed) < 40:
        return None
    errors = sorted(abs(row["prediction"]-row["actual"]) for row in completed)
    rank = min(len(errors), int(np.ceil((len(errors)+1)*COVERAGE)))
    return float(errors[rank-1])


def run(rows):
    months = defaultdict(list)
    for row in rows:
        months[row["month_start"]].append(row)
    records = defaultdict(list)
    for now, entries in sorted(months.items()):
        known = eligible_history(rows, "net", now)
        for leg in ("trend", "breakout"):
            history = [r for r in known if r["leg"] == leg]
            query = [r for r in entries if r["leg"] == leg]
            if len(history) < 70 or not query:
                continue
            x = np.asarray([r["features"] for r in history])
            scaler = StandardScaler().fit(x)
            test = scaler.transform([r["features"] for r in query])
            for target in TARGETS:
                y = np.asarray([r[target] for r in history])
                model = Ridge(alpha=80).fit(scaler.transform(x), np.log1p(y))
                estimates = {"ridge": np.maximum(0, np.expm1(model.predict(test))),
                             "historical_median": np.full(len(query), np.median(y))}
                for name, predicted in estimates.items():
                    log = records[(leg, target, name)]
                    radius = calibration_radius(log, now)
                    for row, point in zip(query, predicted, strict=True):
                        item = {"utc": row["utc"], "month_start": now, "exit_utc": row["exit_utc"], "prediction": float(point),
                                "actual": float(row[target])}
                        if radius is not None:
                            item["lower"] = max(0., float(point)-radius)
                            item["upper"] = float(point)+radius
                        log.append(item)
    return records


def interval_stats(records, cutoff=CUTOFF):
    valid = [r for r in records if r["utc"] >= cutoff and "lower" in r]
    if not valid:
        return {"count": 0}
    y = np.asarray([r["actual"] for r in valid])
    lower = np.asarray([r["lower"] for r in valid])
    upper = np.asarray([r["upper"] for r in valid])
    width = upper-lower
    score = width + 2/(1-COVERAGE)*(np.maximum(lower-y, 0)+np.maximum(y-upper, 0))
    return {"count": len(valid), "coverage": float(np.mean((lower <= y) & (y <= upper))),
            "mean_width": float(width.mean()), "interval_score": float(score.mean()),
            "point_mae": float(np.mean([abs(r["prediction"]-r["actual"]) for r in valid]))}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True,
             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
             exit_candidates=partial(collect_entries, rows))
    records = run(rows)
    results = {"/".join(key): interval_stats(log) for key, log in records.items()}
    stress_results = []

    def replay_stress(windows, allocations, frozen):
        stress_rows = []
        portfolio = evaluate(windows, allocations, frozen,
                             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                             exit_candidates=partial(collect_entries, stress_rows))
        start = min(row["month_start"] for row in stress_rows)
        logs = run([*rows, *stress_rows])
        stress_results.append({"entries": len(stress_rows), "results": {
            "/".join(key): interval_stats(log, start) for key, log in logs.items()}})
        return portfolio

    scenarios = simulated(frozen, (1101901,), evaluator=replay_stress)
    for metadata, stress in zip(scenarios, stress_results, strict=True):
        stress.update(scenario=metadata["scenario"], seed=metadata["seed"])
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "entries": len(rows), "nominal_coverage": COVERAGE,
                 "results": results, "synthetic": stress_results}, REPORT)
    for name, stats in results.items():
        print(name, stats, flush=True)


if __name__ == "__main__":
    main()
