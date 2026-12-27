"""Diagnose probability quality and the stability of the virtual forecast gate."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_context_neighbors import comparison_results
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-forecast-quality-audit.json")
CUTOFF = 1735689600


def month_of(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m")


def loss_difference(row):
    return (row["probability"]-row["win"])**2 - (row["baseline_probability"]-row["win"])**2


def quality(rows):
    if not rows:
        return {"count": 0}
    wins = np.array([row["win"] for row in rows])
    predictions = np.array([row["probability"] for row in rows])
    baseline = np.array([row["baseline_probability"] for row in rows])
    months = defaultdict(list)
    for row in rows:
        months[month_of(row["utc"])].append(loss_difference(row))
    blocks = list(months.values())
    rng = np.random.default_rng(1098001)
    indices = rng.integers(len(blocks), size=(5000, len(blocks)))
    sums = np.array([sum(block) for block in blocks])
    sizes = np.array([len(block) for block in blocks])
    simulated = sums[indices].sum(axis=1)/sizes[indices].sum(axis=1)
    bins = []
    for lower, upper in zip(np.arange(0., 1., .2), np.arange(.2, 1.01, .2), strict=True):
        mask = (predictions >= lower) & ((predictions < upper) if upper < 1 else (predictions <= upper))
        if mask.any():
            bins.append({"count": int(mask.sum()), "mean_prediction": float(predictions[mask].mean()),
                         "observed_win_rate": float(wins[mask].mean())})
    return {"count": len(rows), "months": len(blocks), "win_rate": float(wins.mean()),
            "brier": float(np.mean((predictions-wins)**2)),
            "baseline_brier": float(np.mean((baseline-wins)**2)),
            "brier_difference_month_bootstrap_95": np.quantile(simulated, [.025, .975]).tolist(),
            "auc": float(roc_auc_score(wins, predictions)) if np.unique(wins).size > 1 else None,
            "baseline_auc": float(roc_auc_score(wins, baseline)) if np.unique(wins).size > 1 else None,
            "calibration_bins": bins}


def gate_diagnostics(rows):
    by_month = defaultdict(list)
    for row in rows:
        by_month[month_of(row["utc"])].append(row)
    prior = []
    output = []
    for month, current in sorted(by_month.items()):
        now = int(datetime.strptime(month, "%Y-%m").replace(tzinfo=timezone.utc).timestamp())
        completed = [row for row in prior if row["exit_utc"] < now]
        ordered = sorted(completed, key=lambda row: row["exit_utc"])
        checks = {}
        for size in (30, 60, 120):
            recent = ordered[-size:]
            checks[str(size)] = {"count": len(recent), "enabled": len(recent) >= 30 and
                                 sum(map(loss_difference, recent)) < 0}
        original = completed[-60:]
        old_enabled = len(original) >= 30 and sum(map(loss_difference, original)) < 0
        output.append({"month": month, "count": len(current), "legacy_enabled": bool(old_enabled),
                       "recorded_enabled": bool(current[0]["filter_enabled"]), "exit_order_checks": checks,
                       "changed_recent_sample": {id(row) for row in original} != {id(row) for row in ordered[-60:]}})
        prior.extend(current)
    return output


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    models = {name: Comparison(pooled=True, reliability_gate=True,
                               trainer=partial(train_neighbors, neighbors=20, context=context))
              for name, context in (("previous_neighbors", False), ("context_neighbors", True))}
    evaluator(historical_windows(), allocations, frozen, historical=True,
              exit_candidates=partial(comparison_results, models))
    results = {}
    for name, model in models.items():
        results[name] = {}
        for leg in ("trend", "breakout"):
            rows = [row for row in model.audit if row["leg"] == leg]
            late = [row for row in rows if row["utc"] >= CUTOFF]
            gates = gate_diagnostics(rows)
            late_gates = [row for row in gates if row["month"] >= "2025-01"]
            results[name][leg] = {"late_quality": quality(late), "annual_quality": {
                year: quality([row for row in rows if month_of(row["utc"])[:4] == year])
                for year in sorted({month_of(row["utc"])[:4] for row in rows})},
                "late_gate_coverage": {label: sum(row["count"] for row in late_gates if row["exit_order_checks"][label]["enabled"])
                                       for label in ("30", "60", "120")},
                "gate_audit": gates}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "results": results}, REPORT)
    for name, legs in results.items():
        for leg, result in legs.items():
            print(name, leg, result["late_quality"], result["late_gate_coverage"], flush=True)


if __name__ == "__main__":
    main()
