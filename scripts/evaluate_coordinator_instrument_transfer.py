"""Evaluate transfer between instruments on fixed virtual signal observations."""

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
from scripts.evaluate_slow_trend import PAIRS
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-instrument-transfer.json")
CUTOFF = 1735689600
METHODS = ("full", "no_identity", "held_out")


def fitting_rows(rows, instrument):
    return [row for row in rows if row["pair_index"] != instrument]


def features(rows, identity):
    x = np.asarray([row["features"] for row in rows])
    # Preserve the agent-role column, omit the two explicit asset indicators.
    return x if identity else np.concatenate((x[:, :-3], x[:, -1:]), axis=1)


def fit(history, queries, identity):
    y = np.asarray([r["net_won"] for r in history])
    if len(history) < 70 or np.unique(y).size < 2:
        return None
    output = forecast_models(features(history, identity), y, features(queries, identity))
    return (output["linear"]+output["shallow_trees"])/2


def predict(entries, prior=()):
    all_rows = [*prior, *entries]
    monthly = defaultdict(list)
    for row in entries:
        monthly[row["month_start"]].append(row)
    audits = defaultdict(list)
    for now, queries in sorted(monthly.items()):
        history = eligible_history(all_rows, "net", now)
        if len(history) < 120:
            continue
        full = fit(history, queries, True)
        anonymous = fit(history, queries, False)
        if full is None or anonymous is None:
            continue
        for pair in range(len(PAIRS)):
            positions = [i for i, row in enumerate(queries) if row["pair_index"] == pair]
            if not positions:
                continue
            selected = [queries[i] for i in positions]
            held_out = fitting_rows(history, pair)
            transferred = fit(held_out, selected, False)
            if transferred is None:
                continue
            baseline = {leg: float(np.mean([r["net_won"] for r in history if r["leg"] == leg])) for leg in ("trend", "breakout")}
            excluded_baseline = {leg: float(np.mean([r["net_won"] for r in held_out if r["leg"] == leg])) for leg in ("trend", "breakout")}
            for name, probabilities in (("full", full[positions]), ("no_identity", anonymous[positions]), ("held_out", transferred)):
                for row, probability in zip(selected, probabilities, strict=True):
                    audits[name].append({"utc": row["utc"], "leg": row["leg"], "pair_index": pair,
                                         "win": bool(row["net_won"]), "probability": float(probability),
                                         "baseline_probability": baseline[row["leg"]],
                                         "excluded_baseline_probability": excluded_baseline[row["leg"]]})
    return audits


def metrics(audits, cutoff):
    result = {}
    for name, audit in audits.items():
        result[name] = {}
        late = [r for r in audit if r["utc"] >= cutoff]
        for group, rows in [(pair, [r for r in late if r["pair_index"] == i]) for i, pair in enumerate(PAIRS)]+[("all", late)]:
            result[name][group] = quality(rows)
            if rows:
                result[name][group]["excluded_baseline_brier"] = float(np.mean([(r["excluded_baseline_probability"]-r["win"])**2 for r in rows]))
    return result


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
        stress.append({"results": metrics(predict(entries, prior=rows), min(r["month_start"] for r in entries))})
        return portfolio

    scenarios = simulated(frozen, (1109101,), evaluator=replay)
    for metadata, trial in zip(scenarios, stress, strict=True):
        trial.update(scenario=metadata["scenario"], seed=metadata["seed"])
    summary = {}
    for name in METHODS:
        summary[name] = {}
        for group in (*PAIRS, "all"):
            scores = [trial["results"][name][group] for trial in stress if trial["results"][name][group]["count"]]
            counts = [r["count"] for r in scores]
            summary[name][group] = {"count": sum(counts), "brier": float(np.average([r["brier"] for r in scores], weights=counts)),
                                    "baseline_brier": float(np.average([r["baseline_brier"] for r in scores], weights=counts)),
                                    "excluded_baseline_brier": float(np.average([r["excluded_baseline_brier"] for r in scores], weights=counts))}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "historical": historical, "synthetic": summary,
                 "synthetic_runs": stress}, REPORT)
    for name in METHODS:
        print(name, {group: round(historical[name][group]["brier"], 4) for group in (*PAIRS, "all")}, summary[name], flush=True)


if __name__ == "__main__":
    main()
