"""Check clustered virtual observations and reweight correlated training examples."""

import json
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_coordinator_forecast_quality import quality
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_targets import collect_entries, eligible_history, forecast_models
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate, simulated
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-clustered-learning.json")
CUTOFF = 1735689600
SEEDS = (1108101, 1108102)
METHODS = {"unweighted": None, "day_weighted": 1, "three_day_weighted": 3}


def cluster_weights(rows, days):
    groups = [row["utc"]//(days*86400) for row in rows]
    counts = Counter(groups)
    weights = np.asarray([1/counts[group] for group in groups])
    return weights/weights.mean()


def sample_stats(rows):
    results = {"entries": len(rows)}
    for days in (1, 3, 7):
        counts = np.asarray(list(Counter(row["utc"]//(days*86400) for row in rows).values()))
        results[str(days)] = {"occupied_blocks": len(counts), "multi_entry_blocks": int((counts > 1).sum()),
                              "entries_in_multi_entry_blocks": int(counts[counts > 1].sum()),
                              "kish_equally_correlated_block_count": float(counts.sum()**2/np.sum(counts**2))}
    return results


def predict(entries, prior=()):
    all_rows = [*prior, *entries]
    monthly = defaultdict(list)
    for row in entries:
        monthly[row["month_start"]].append(row)
    audits = defaultdict(list)
    for now, queries in sorted(monthly.items()):
        known = eligible_history(all_rows, "net", now)
        if len(known) < 100:
            continue
        x = np.asarray([r["features"] for r in known])
        y = np.asarray([r["net_won"] for r in known])
        if np.unique(y).size < 2:
            continue
        query = np.asarray([r["features"] for r in queries])
        baseline = {leg: float(np.mean([r["net_won"] for r in known if r["leg"] == leg])) for leg in ("trend", "breakout")}
        for name, days in METHODS.items():
            weights = cluster_weights(known, days) if days is not None else None
            predictions = forecast_models(x, y, query, sample_weight=weights)
            combined = (predictions["linear"]+predictions["shallow_trees"])/2
            for row, probability in zip(queries, combined, strict=True):
                audits[name].append({"utc": row["utc"], "leg": row["leg"], "probability": float(probability),
                                     "baseline_probability": baseline[row["leg"]], "win": bool(row["net_won"])})
    return audits


def metrics(audits, cutoff):
    return {method: {leg: quality([r for r in audit if r["utc"] >= cutoff and r["leg"] == leg])
                     for leg in ("trend", "breakout")} for method, audit in audits.items()}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    transform = partial(exit_bands, settings=SETTINGS["adaptive_slow"])
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True, band_transform=transform,
             exit_candidates=partial(collect_entries, rows))
    historical = metrics(predict(rows), CUTOFF)
    stress = []

    def replay(windows, allocations, frozen):
        entries = []
        portfolio = evaluate(windows, allocations, frozen, band_transform=transform,
                             exit_candidates=partial(collect_entries, entries))
        audit = predict(entries, prior=rows)
        stress.append({"sample": sample_stats(entries), "results": metrics(audit, min(r["month_start"] for r in entries))})
        return portfolio

    scenarios = simulated(frozen, SEEDS, evaluator=replay)
    for metadata, trial in zip(scenarios, stress, strict=True):
        trial.update(scenario=metadata["scenario"], seed=metadata["seed"])
    summary = {}
    for name in METHODS:
        summary[name] = {}
        for leg in ("trend", "breakout"):
            scores = [trial["results"][name][leg] for trial in stress]
            counts = [r["count"] for r in scores]
            summary[name][leg] = {"count": sum(counts), "brier": float(np.average([r["brier"] for r in scores], weights=counts)),
                                  "baseline_brier": float(np.average([r["baseline_brier"] for r in scores], weights=counts))}
    sample = sample_stats(rows)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "sample": sample, "historical": historical,
                 "synthetic": summary, "synthetic_runs": stress}, REPORT)
    print(sample, flush=True)
    for name in METHODS:
        print(name, {leg: round(historical[name][leg]["brier"], 4) for leg in ("trend", "breakout")}, summary[name], flush=True)


if __name__ == "__main__":
    main()
