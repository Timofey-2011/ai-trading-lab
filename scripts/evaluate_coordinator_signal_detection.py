"""Positive and negative controls for detecting serial dependence in virtual data."""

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
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-signal-detection.json")
WINDOWS = (168, 720)
CUTOFF = 1735689600
THRESHOLD = 2.576


def dependence_scores(returns):
    signs = np.sign(returns)
    products = signs[:-1]*signs[1:]
    signed = float(products.mean()*np.sqrt(len(products)))
    if np.std(returns[:-1]) == 0 or np.std(returns[1:]) == 0:
        return {"sign": 0., "pearson": 0., "robust_product": 0.}
    pearson = float(np.corrcoef(returns[:-1], returns[1:])[0, 1]*np.sqrt(len(products)))
    cross = (returns[:-1]-returns[:-1].mean())*(returns[1:]-returns[1:].mean())
    normalizer = np.sqrt(np.dot(cross, cross))
    robust = float(cross.sum()/normalizer) if normalizer > 0 else 0.
    return {"sign": signed, "pearson": pearson, "robust_product": robust}


def synthetic_returns(seed, hours, phi, clustered=False):
    rng = np.random.default_rng(seed)
    innovations = rng.normal(size=hours)
    if clustered:
        scales = np.repeat(rng.choice((.5, 2.5), size=int(np.ceil(hours/48))), 48)[:hours]
        innovations *= scales
    output = np.empty(hours)
    last = 0.
    for i, innovation in enumerate(innovations):
        last = phi*last+innovation
        output[i] = last
    return output


def synthetic_controls(seed_offset=0):
    cases = {"null": (0., False), "null_clustered_volatility": (0., True), "weak_positive": (.10, False),
             "strong_positive": (.35, False), "weak_negative": (-.10, False), "strong_negative": (-.35, False)}
    outcomes = {}
    for j, (name, (phi, clustered)) in enumerate(cases.items()):
        trials = []
        for seed in range(1114101+j*100+seed_offset, 1114109+j*100+seed_offset):
            series = synthetic_returns(seed, 365*24+720, phi, clustered)
            observations = defaultdict(list)
            for now in range(720, len(series), 24):
                for window in WINDOWS:
                    for method, statistic in dependence_scores(series[now-window:now]).items():
                        observations[f"{window}_{method}"].append(int(np.sign(statistic)) if abs(statistic) >= THRESHOLD else 0)
            trials.append({"seed": seed, "rates": {key: {"count": len(values), "detected": float(np.mean(np.asarray(values) != 0)),
                                                         "correct_sign": float(np.mean(np.asarray(values) == np.sign(phi)))}
                                                   for key, values in observations.items()}})
        outcomes[name] = {"phi": phi, "trials": trials, "mean_rates": {
            key: {metric: float(np.mean([trial["rates"][key][metric] for trial in trials])) for metric in ("detected", "correct_sign")}
            for key in trials[0]["rates"]}}
    return outcomes


def collect(rows, data, trend, breakout, first, last):
    start = len(rows)
    output = collect_entries(rows, data, trend, breakout, first, last)
    log_price = np.log(data[1][:, 0])
    for row in rows[start:]:
        at = int(np.searchsorted(data[0].times, row["utc"]))
        row["dependence"] = {}
        for window in WINDOWS:
            if at > window:
                scores = dependence_scores(np.diff(log_price[at-window-1:at]))
                row["dependence"].update({f"{window}_{key}": abs(value) >= THRESHOLD for key, value in scores.items()})
    return output


def historical_probe(rows):
    periods = defaultdict(list)
    for row in rows:
        periods[row["month_start"]].append(row)
    audit = []
    for now, entries in sorted(periods.items()):
        history = eligible_history(rows, "net", now)
        if len(history) < 100:
            continue
        x = np.asarray([r["features"] for r in history])
        y = np.asarray([r["net_won"] for r in history])
        if np.unique(y).size < 2:
            continue
        scores = forecast_models(x, y, np.asarray([r["features"] for r in entries]))
        predictions = (scores["linear"]+scores["shallow_trees"])/2
        for row, prediction in zip(entries, predictions, strict=True):
            if row["utc"] < CUTOFF:
                continue
            same = [r["net_won"] for r in history if r["leg"] == row["leg"]]
            audit.append({"utc": row["utc"], "leg": row["leg"], "win": bool(row["net_won"]),
                          "probability": float(prediction), "baseline_probability": float(np.mean(same)),
                          "dependence": row["dependence"]})
    result = {}
    for leg in ("trend", "breakout"):
        result[leg] = {}
        group = [r for r in audit if r["leg"] == leg]
        for window in WINDOWS:
            for method in ("sign", "pearson", "robust_product"):
                key = f"{window}_{method}"
                result[leg][key] = {"detected": quality([r for r in group if r["dependence"].get(key) is True]),
                                    "not_detected": quality([r for r in group if r["dependence"].get(key) is False])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent seed group.")
    args = parser.parse_args()
    controls = synthetic_controls(seed_offset=10000 if args.fresh else 0)
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True,
             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
             exit_candidates=partial(collect, rows))
    probe = historical_probe(rows)
    report_path = Path(".local/coordinator-signal-detection-fresh.json") if args.fresh else REPORT
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "synthetic_controls": controls, "historical_probe": probe,
                 "detector_definition": "absolute approximate serial-dependence statistic >= 2.576"}, report_path)
    for name, result in controls.items():
        print(name, result["mean_rates"], flush=True)
    for leg, groups in probe.items():
        print(leg, {name: {key: (value["count"], round(value.get("brier", 0), 4), round(value.get("baseline_brier", 0), 4))
                           for key, value in group.items()} for name, group in groups.items()}, flush=True)


if __name__ == "__main__":
    main()
