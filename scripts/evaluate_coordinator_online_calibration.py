"""Evaluate online probability calibration on fixed virtual-trade observations."""

import argparse
import json
from collections import defaultdict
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


REPORT = Path(".local/coordinator-online-calibration.json")
CUTOFF = 1735689600
SEEDS = (1105101, 1105102)
METHODS = ("historical", "recent", "raw", "adaptive", "anchored")


def adaptive_weight(records, leg, now, anchor="recent"):
    completed = sorted((r for r in records if r["leg"] == leg and r["exit_utc"] < now),
                       key=lambda r: r["exit_utc"])[-60:]
    if len(completed) < 30:
        return 0.
    recent = np.asarray([r[anchor] for r in completed])
    raw = np.asarray([r["raw"] for r in completed])
    outcome = np.asarray([r["win"] for r in completed])
    delta = raw-recent
    # A penalty toward zero limits how much a small validation window can change the blend.
    return float(np.clip(np.dot(delta, outcome-recent)/(np.dot(delta, delta)+.25), 0., 1.))


def predict(entries, prior=(), initial=()):
    all_rows = [*prior, *entries]
    log = list(initial)
    months = defaultdict(list)
    for row in entries:
        months[row["month_start"]].append(row)
    for now, queries in sorted(months.items()):
        known = eligible_history(all_rows, "net", now)
        if len(known) < 100:
            continue
        x = np.asarray([r["features"] for r in known])
        y = np.asarray([r["net_won"] for r in known])
        if np.unique(y).size < 2:
            continue
        output = forecast_models(x, y, np.asarray([r["features"] for r in queries]))
        raw = (output["linear"]+output["shallow_trees"])/2
        for leg in ("trend", "breakout"):
            group = sorted((r for r in known if r["leg"] == leg), key=lambda r: r["exit_utc"])
            if len(group) < 30:
                continue
            historical = float(np.mean([r["net_won"] for r in group]))
            recent_group = group[-60:]
            recent = (sum(r["net_won"] for r in recent_group)+30*historical)/(len(recent_group)+30)
            weight = adaptive_weight(log, leg, now)
            anchored_weight = adaptive_weight(log, leg, now, anchor="historical")
            for idx, row in enumerate(queries):
                if row["leg"] != leg:
                    continue
                log.append({"utc": row["utc"], "exit_utc": row["exit_utc"], "leg": leg,
                            "win": bool(row["net_won"]), "historical": historical, "recent": float(recent),
                            "raw": float(raw[idx]), "weight": weight,
                            "adaptive": float(recent+weight*(raw[idx]-recent)), "anchored_weight": anchored_weight,
                            "anchored": float(historical+anchored_weight*(raw[idx]-historical))})
    return log[len(initial):]


def metrics(records, cutoff):
    result = {}
    for method in METHODS:
        result[method] = {}
        for leg in ("trend", "breakout"):
            late = [{**r, "probability": r[method], "baseline_probability": r["historical"]}
                    for r in records if r["utc"] >= cutoff and r["leg"] == leg]
            result[method][leg] = quality(late)
            if method in ("adaptive", "anchored") and late:
                field = "weight" if method == "adaptive" else "anchored_weight"
                result[method][leg]["mean_model_weight"] = float(np.mean([r[field] for r in late]))
    return result


def synthetic_summary(stress):
    result = {}
    for method in METHODS:
        result[method] = {}
        for leg in ("trend", "breakout"):
            observations = [row["results"][method][leg] for row in stress]
            counts = np.asarray([r["count"] for r in observations])
            errors = np.asarray([r["brier"] for r in observations])
            baselines = np.asarray([r["baseline_brier"] for r in observations])
            result[method][leg] = {"count": int(counts.sum()), "brier": float(np.average(errors, weights=counts)),
                                   "baseline_brier": float(np.average(baselines, weights=counts)),
                                   "years_better_than_baseline": int((errors < baselines-1e-12).sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent synthetic seed group.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    transform = partial(exit_bands, settings=SETTINGS["adaptive_slow"])
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True, band_transform=transform,
             exit_candidates=partial(collect_entries, rows))
    initial = predict(rows)
    historical = metrics(initial, CUTOFF)
    stress = []

    def replay(windows, allocations, frozen):
        entries = []
        portfolio = evaluate(windows, allocations, frozen, band_transform=transform,
                             exit_candidates=partial(collect_entries, entries))
        audit = predict(entries, prior=rows, initial=initial)
        stress.append({"entries": len(entries), "results": metrics(audit, min(r["month_start"] for r in entries))})
        return portfolio

    seeds = (1106201, 1106202) if args.fresh else SEEDS
    scenarios = simulated(frozen, seeds, evaluator=replay)
    for metadata, trial in zip(scenarios, stress, strict=True):
        trial.update(scenario=metadata["scenario"], seed=metadata["seed"])
    summary = synthetic_summary(stress)
    report_path = Path(".local/coordinator-online-calibration-fresh.json") if args.fresh else REPORT
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "historical": historical, "synthetic": summary,
                 "synthetic_runs": stress}, report_path)
    for name in METHODS:
        print(name, {leg: round(historical[name][leg]["brier"], 4) for leg in ("trend", "breakout")},
              summary[name], flush=True)


if __name__ == "__main__":
    main()
