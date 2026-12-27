"""Compare asymmetric error intervals on historical and synthetic virtual outcomes."""

import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_intervals import CUTOFF, COVERAGE, interval_stats, run
from scripts.evaluate_coordinator_forecast_targets import collect_entries
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate, simulated
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-tail-intervals.json")
SEEDS = (1103101, 1103102)


def asymmetric_bounds(records, now, scale_floor=None):
    completed = sorted((r for r in records if r["exit_utc"] < now), key=lambda r: r["exit_utc"])[-120:]
    if len(completed) < 40:
        return None
    errors = sorted((r["actual"]-r["prediction"])/max(r["prediction"], scale_floor)
                    if scale_floor is not None else r["actual"]-r["prediction"] for r in completed)
    n = len(errors)
    lower_rank = max(1, int(np.floor((n+1)*(1-COVERAGE)/2)))
    upper_rank = min(n, int(np.ceil((n+1)*(1+COVERAGE)/2)))
    return errors[lower_rank-1], errors[upper_rank-1]


def recalibrate(records, scale_floor=None):
    months = defaultdict(list)
    for row in records:
        months[row["month_start"]].append(row)
    past, output = [], []
    for now, entries in sorted(months.items()):
        bounds = asymmetric_bounds(past, now, scale_floor)
        if bounds is not None:
            for row in entries:
                point = row["prediction"]
                scale = max(point, scale_floor) if scale_floor is not None else 1.
                output.append({**row, "lower": max(0., point+bounds[0]*scale),
                               "upper": max(0., point+bounds[1]*scale)})
        past.extend(entries)
    return output


def tail_stats(records, cutoff):
    results = interval_stats(records, cutoff)
    valid = [r for r in records if r["utc"] >= cutoff and "lower" in r]
    if not valid:
        return results
    upper_misses = [r["actual"]-r["upper"] for r in valid if r["actual"] > r["upper"]]
    results.update(upper_miss_rate=len(upper_misses)/len(valid),
                   lower_miss_rate=sum(r["actual"] < r["lower"] for r in valid)/len(valid),
                   max_upper_miss=max(upper_misses, default=0.))
    return results


def evaluate_intervals(rows, cutoff):
    output = {}
    for (leg, target, model), records in run(rows).items():
        output[f"{leg}/{target}/{model}/symmetric"] = tail_stats(records, cutoff)
        if model == "ridge":
            for method, scale in (("asymmetric", None), ("scaled_asymmetric", 24. if target == "duration_hours" else 1.)):
                output[f"{leg}/{target}/{model}/{method}"] = tail_stats(recalibrate(records, scale), cutoff)
    return output


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    transform = partial(exit_bands, settings=SETTINGS["adaptive_slow"])
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True, band_transform=transform,
             exit_candidates=partial(collect_entries, rows))
    historical = evaluate_intervals(rows, CUTOFF)
    stressed = []

    def replay(windows, allocations, frozen):
        examples = []
        portfolio = evaluate(windows, allocations, frozen, band_transform=transform,
                             exit_candidates=partial(collect_entries, examples))
        start = min(row["month_start"] for row in examples)
        stressed.append({"entries": len(examples), "results": evaluate_intervals([*rows, *examples], start)})
        return portfolio

    scenarios = simulated(frozen, SEEDS, evaluator=replay)
    for metadata, stress in zip(scenarios, stressed, strict=True):
        stress.update(scenario=metadata["scenario"], seed=metadata["seed"])
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "nominal_coverage": COVERAGE,
                 "historical": historical, "synthetic": stressed}, REPORT)
    for name in historical:
        print(name, historical[name], flush=True)


if __name__ == "__main__":
    main()
