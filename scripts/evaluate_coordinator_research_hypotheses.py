"""Evaluate uncertainty, additional information, and specialist forecasts in the virtual lab."""

import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from lab.research_archive import ROOT as DEPTH_ROOT, read_depth
from scripts.audit_coordinator_forecast_quality import quality
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_targets import collect_entries, eligible_history, forecast_models
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_trade_flow import ROOT as FLOW_ROOT, FlowFeatures
from scripts.evaluate_slow_trend import PAIRS
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-research-hypotheses.json")
CUTOFF = 1735689600


def load_flow():
    index = {pair: {} for pair in PAIRS}
    for pair in PAIRS:
        for path in FLOW_ROOT.glob(f"{pair}-*.json"):
            data = json.loads(path.read_bytes())
            index[pair].update({row[0]: row[1:] for row in data["rows"]})
    return FlowFeatures(index)


def collect(rows, flow, data, trend, breakout, first, last):
    start = len(rows)
    result = collect_entries(rows, data, trend, breakout, first, last)
    new = rows[start:]
    if not new:
        return result
    at = np.searchsorted(data[0].times, [r["utc"] for r in new])-1
    pairs = np.array([r["pair_index"] for r in new])
    sides = np.array([r["direction"] for r in new])
    extras = flow(data, at, pairs, sides)
    for row, extra in zip(new, extras, strict=True):
        row["flow"] = extra
        row["depth_available"] = read_depth(DEPTH_ROOT, PAIRS[row["pair_index"]], row["utc"]*1000-1, 60_000) is not None
    return result


def predictions(rows):
    months = defaultdict(list)
    for row in rows:
        months[row["month_start"]].append(row)
    forecasts = defaultdict(list)
    continuous = defaultdict(list)
    for now, entries in sorted(months.items()):
        for leg in ("trend", "breakout"):
            queries = [r for r in entries if r["leg"] == leg]
            known = eligible_history(rows, "net", now)
            same = [r for r in known if r["leg"] == leg]
            if not queries or len(same) < 70:
                continue
            base = float(np.mean([r["net_won"] for r in same]))
            for name, history, use_flow in (("shared", known, False), ("shared_with_flow", known, True),
                                            ("specialist", same, False)):
                def vector(row):
                    return np.r_[row["features"], row["flow"]] if use_flow else row["features"]
                x = np.asarray([vector(r) for r in history])
                y = np.asarray([r["net_won"] for r in history])
                test = np.asarray([vector(r) for r in queries])
                if np.unique(y).size < 2:
                    continue
                models = forecast_models(x, y, test)
                for i, row in enumerate(queries):
                    a, b = models["linear"][i], models["shallow_trees"][i]
                    forecasts[name].append({"utc": row["utc"], "leg": leg, "win": bool(row["net_won"]),
                                            "probability": float((a+b)/2), "baseline_probability": base,
                                            "disagreement": float(abs(a-b))})
            for target in ("duration_hours", "absolute_move_pct"):
                for name, history in (("shared", known), ("specialist", same)):
                    x = np.asarray([r["features"] for r in history])
                    y = np.asarray([r[target] for r in history])
                    scaler = StandardScaler().fit(x)
                    model = Ridge(alpha=80).fit(scaler.transform(x), np.log1p(y))
                    estimates = np.maximum(0, np.expm1(model.predict(scaler.transform([r["features"] for r in queries]))))
                    median = float(np.median([r[target] for r in same]))
                    for row, estimate in zip(queries, estimates, strict=True):
                        if row["utc"] >= CUTOFF:
                            continuous[f"{target}_{name}_{leg}"].append((abs(estimate-row[target]), abs(median-row[target])))
    return forecasts, continuous


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True,
             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
             exit_candidates=partial(collect, rows, load_flow()))
    matched = [r for r in rows if np.isfinite(r["flow"]).all()]
    forecasts, continuous = predictions(matched)
    report = {}
    for name, audit in forecasts.items():
        report[name] = {}
        for leg in ("trend", "breakout"):
            past = [r for r in audit if r["leg"] == leg and r["utc"] < CUTOFF]
            late = [r for r in audit if r["leg"] == leg and r["utc"] >= CUTOFF]
            threshold = float(np.median([r["disagreement"] for r in past]))
            agree = [r for r in late if r["disagreement"] <= threshold]
            disagree = [r for r in late if r["disagreement"] > threshold]
            report[name][leg] = {"all": quality(late), "agreement": quality(agree), "disagreement": quality(disagree),
                                 "development_threshold": threshold}
    magnitude = {name: {"count": len(values), "mae": float(np.mean(values, axis=0)[0]),
                        "baseline_mae": float(np.mean(values, axis=0)[1])} for name, values in continuous.items()}
    coverage = {"entries": len(rows), "flow_entries": len(matched), "depth_entries": sum(r["depth_available"] for r in rows)}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "coverage": coverage, "classification": report, "continuous": magnitude}, REPORT)
    print(coverage, flush=True)
    for name, legs in report.items():
        print(name, {leg: {part: (scores[part]["count"], round(scores[part]["brier"], 4))
                           for part in ("all", "agreement", "disagreement")} for leg, scores in legs.items()}, flush=True)
    print(magnitude, flush=True)


if __name__ == "__main__":
    main()
