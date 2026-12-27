"""Measure distribution shift and forecast error on frozen virtual entry samples."""

import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from scripts.audit_coordinator_forecast_quality import quality
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_targets import collect_entries, eligible_history, forecast_models
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-distribution-shift.json")
CUTOFF = 1735689600
FEATURES = ("asset_trend_6h", "asset_trend_12h", "asset_trend_24h", "asset_trend_48h",
            "asset_trend_96h", "asset_trend_168h", "btc_trend_6h", "btc_trend_24h",
            "btc_trend_96h", "btc_trend_168h", "breadth", "asset_volatility", "btc_volatility",
            "relative_momentum", "direction", "other_agent_alignment", "asset_pressure", "btc_pressure",
            "asset_efficiency", "btc_efficiency", "funding", "eth", "sol", "agent_role")


def forecasts(rows):
    months = defaultdict(list)
    for row in rows:
        months[row["month_start"]].append(row)
    audits = []
    for now, entries in sorted(months.items()):
        known = eligible_history(rows, "net", now)
        if len(known) < 100:
            continue
        x = np.asarray([r["features"] for r in known])
        y = np.asarray([r["net_won"] for r in known])
        if np.unique(y).size < 2:
            continue
        query = np.asarray([r["features"] for r in entries])
        output = forecast_models(x, y, query)
        for leg in ("trend", "breakout"):
            past = [r for r in known if r["leg"] == leg]
            selected = [i for i, row in enumerate(entries) if row["leg"] == leg]
            if len(past) < 30 or not selected:
                continue
            features = np.asarray([r["features"][:-1] for r in past])
            scaler = StandardScaler().fit(features)
            distances = pairwise_distances(scaler.transform(query[selected, :-1]), scaler.transform(features))
            nearest = np.partition(distances, 19, axis=1)[:, :20].mean(axis=1)
            baseline = float(np.mean([r["net_won"] for r in past]))
            for idx, distance in zip(selected, nearest, strict=True):
                row = entries[idx]
                audits.append({"utc": row["utc"], "leg": leg, "win": bool(row["net_won"]),
                               "probability": float((output["linear"][idx]+output["shallow_trees"][idx])/2),
                               "baseline_probability": baseline, "distance": float(distance),
                               "btc_efficiency": float(row["features"][-5]),
                               "asset_volatility": float(row["raw_features"][11])})
    return audits


def shift(rows, leg):
    early = [r for r in rows if r["utc"] < CUTOFF and r["leg"] == leg]
    late = [r for r in rows if r["utc"] >= CUTOFF and r["leg"] == leg]
    a = np.asarray([r["features"] for r in early])
    b = np.asarray([r["features"] for r in late])
    scale = a.std(axis=0)
    differences = (b.mean(axis=0)-a.mean(axis=0))/np.where(scale > 1e-10, scale, 1.)
    return {"counts": [len(a), len(b)], "win_rates": [float(np.mean([r["net_won"] for r in part])) for part in (early, late)],
            "standardized_mean_shift": dict(zip(FEATURES, differences.tolist(), strict=True))}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True,
             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
             exit_candidates=partial(collect_entries, rows))
    audit = forecasts(rows)
    results = {}
    for leg in ("trend", "breakout"):
        development = [r for r in audit if r["utc"] < CUTOFF and r["leg"] == leg]
        later = [r for r in audit if r["utc"] >= CUTOFF and r["leg"] == leg]
        groups = {}
        for metric in ("distance", "btc_efficiency", "asset_volatility"):
            threshold = float(np.median([r[metric] for r in development]))
            groups[metric] = {"development_median": threshold,
                              "lower": quality([r for r in later if r[metric] <= threshold]),
                              "higher": quality([r for r in later if r[metric] > threshold])}
        results[leg] = {"feature_shift": shift(rows, leg), "development": quality(development),
                        "later": quality(later), "groups": groups}
        print(leg, {name: {part: (g[part]["count"], round(g[part]["brier"], 4), round(g[part]["baseline_brier"], 4))
                           for part in ("lower", "higher")} for name, g in groups.items()}, flush=True)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "entries": len(rows), "results": results}, REPORT)


if __name__ == "__main__":
    main()
