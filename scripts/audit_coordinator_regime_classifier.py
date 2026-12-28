"""Evaluate a causal virtual market-regime diagnostic on independent artificial years."""

import argparse
import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report

LOOKBACK = 24 * 28
CONTROLS = ("persistent_drift", "volatile_drift", "reversal")
METHODS = ("variance_ratio", "classifier")


def observations(windows):
    rows = []
    for data, _, month, start, stop in windows:
        market, closes = data[:2]
        for at in range(start, stop, 24 * 7):
            if at < LOOKBACK + 96:
                continue
            prices = np.log(closes[at - LOOKBACK - 96:at])
            hourly = np.diff(prices[-LOOKBACK - 1:], axis=0)
            variance = np.maximum(np.var(hourly, axis=0), 1e-12)
            ratios = []
            for horizon in (6, 12, 24, 48, 96):
                sample = prices[-LOOKBACK - horizon:]
                ratios.append(float(np.median(np.var(sample[horizon:] - sample[:-horizon], axis=0)
                                              / (horizon * variance))))
            efficiency = float(np.median(abs(prices[-1] - prices[-LOOKBACK - 1])
                                         / np.maximum(abs(hourly).sum(axis=0), 1e-12)))
            drift = float(np.median(abs(hourly.mean(axis=0)) / np.sqrt(variance)))
            utc = int(market.times[at])
            rows.append({"utc": utc, "month": month,
                         "day": datetime.fromtimestamp(utc, timezone.utc).timetuple().tm_yday,
                         "features": [*ratios, efficiency, drift]})
    return rows


def control_moves(rng, hours, month, drift, noise, *, variant):
    scale = np.ones(hours)
    if variant == "volatile_drift":
        scale[hours // 3:2 * hours // 3] = 2.1
    common = rng.normal(drift, noise, hours) * scale
    if variant == "persistent_drift":
        common += np.sin(np.arange(hours) * 2 * np.pi / 168) * noise * .12
    if variant == "reversal":
        common = common - drift + drift * (1 if month < 7 else -1)
    changes = common[:, None] * np.array([1., 1.15, 1.3])
    changes += rng.normal(0, noise, (hours, 3)) * np.array([.15, .55, .8])
    return changes, np.zeros((hours, 3))


def scenario_rows(seed, generator, drift):
    contracts = fictional_contracts(seed=seed, regimes=[("virtual", drift, .0022, 0.)] * 12,
                                    generate_moves=generator, warmup_days=45)
    data = study_data(contracts)
    return observations([(data, None, *month) for month in periods(data[0], YEAR)])


def make_run(scenario, seed, positive):
    if positive:
        generator, drift = partial(irregular_moves, scenario=scenario), 0.
    else:
        generator = partial(control_moves, variant=scenario)
        drift = (1 if seed % 2 else -1) * .00012
    return {"scenario": scenario, "seed": seed, "positive": positive,
            "observations": scenario_rows(seed, generator, drift)}


def group(start, count):
    return [make_run(scenario, start + 100 * index + offset, positive)
            for positive, names in ((True, SCENARIOS), (False, CONTROLS))
            for index, scenario in enumerate(names, 0 if positive else 3)
            for offset in range(count)]


def fit(runs):
    features = np.asarray([row["features"] for run in runs for row in run["observations"]])
    labels = np.asarray([int(run["positive"]) for run in runs for row in run["observations"]])
    classifier = LogisticRegression(max_iter=400)
    if "alpha" in classifier.get_params():
        classifier.set_params(alpha=10.)
    else:
        classifier.set_params(C=.1)
    return make_pipeline(StandardScaler(), classifier).fit(features, labels)


def predict(model, rows):
    probabilities = model.predict_proba(np.asarray([row["features"] for row in rows]))[:, 1]
    for row, probability in zip(rows, probabilities, strict=True):
        row.update(classifier=float(probability), variance_ratio=float(row["features"][2]))


def warning(row, method, thresholds):
    return row[method] > thresholds[method] if method == "classifier" else row[method] < thresholds[method]


def status(rows, method, thresholds):
    alerts = [row for row in rows if warning(row, method, thresholds)]
    return {"checks": len(rows), "warnings": len(alerts),
            "first_warning_day": alerts[0]["day"] if alerts else None}


def aggregate(runs, method, thresholds):
    values = [status(run["observations"], method, thresholds) for run in runs]
    detected = [row["first_warning_day"] for row in values if row["first_warning_day"] is not None]
    return {"years": len(runs), "years_detected": len(detected), "checks": sum(row["checks"] for row in values),
            "warnings": sum(row["warnings"] for row in values),
            "median_first_warning_day": median(detected) if detected else None}


def switching_moves(rng, hours, month, drift, noise, *, begin, end, scenario):
    if begin <= month <= end:
        return irregular_moves(rng, hours, month, 0., noise, scenario=scenario, reversion_bounds=(.004, .022))
    return control_moves(rng, hours, month, drift, noise, variant="volatile_drift")


def transition_study(model, thresholds):
    runs = []
    for phase, (begin, end) in enumerate(((4, 6), (7, 9), (3, 10))):
        for index, scenario in enumerate(SCENARIOS):
            for offset in range(6):
                seed = 1343101 + phase * 1000 + index * 100 + offset
                generator = partial(switching_moves, begin=begin, end=end, scenario=scenario)
                rows = scenario_rows(seed, generator, .00012 * (1 if offset % 2 else -1))
                predict(model, rows)
                for row in rows:
                    month = int(row["month"][-2:])
                    row["irregular"] = begin <= month <= end
                results = {}
                for method in METHODS:
                    irregular = [row for row in rows if row["irregular"]]
                    controls = [row for row in rows if not row["irregular"]]
                    first = datetime(YEAR, begin, 1, tzinfo=timezone.utc).timetuple().tm_yday
                    alerts = [row for row in irregular if warning(row, method, thresholds)]
                    results[method] = {"irregular_checks": len(irregular), "irregular_alerts": len(alerts),
                                       "control_checks": len(controls),
                                       "control_alerts": sum(warning(row, method, thresholds) for row in controls),
                                       "delay_days": alerts[0]["day"] - first if alerts else None}
                runs.append({"seed": seed, "scenario": scenario, "range_months": [begin, end],
                             "results": results, "observations": rows})
    totals = {}
    for method in METHODS:
        values = [run["results"][method] for run in runs]
        delays = [r["delay_days"] for r in values if r["delay_days"] is not None]
        totals[method] = {key: sum(row[key] for row in values)
                          for key in ("irregular_checks", "irregular_alerts", "control_checks", "control_alerts")}
        totals[method].update(years=len(runs), years_detected=len(delays), median_delay_days=median(delays) if delays else None)
    return {"results": totals, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transitions", action="store_true", help="Test fresh years containing mixed market states.")
    args = parser.parse_args()
    model = fit(group(1321201, 6))
    history = observations(historical_windows())
    predict(model, history)
    dev = [row for row in history if row["month"] < "2025-01"]
    late = [row for row in history if row["month"] >= "2025-01"]
    thresholds = {"classifier": float(np.quantile([r["classifier"] for r in dev], .95)),
                  "variance_ratio": float(np.quantile([r["variance_ratio"] for r in dev], .05))}
    if args.transitions:
        result = transition_study(model, thresholds)
        path = Path(".local/coordinator-regime-classifier-transitions.json")
    else:
        fresh = group(1328201, 8)
        for run in fresh:
            predict(model, run["observations"])
        groups = {"irregular": [r for r in fresh if r["positive"]], "controls": [r for r in fresh if not r["positive"]]}
        groups.update({name: [r for r in fresh if r["scenario"] == name] for name in (*SCENARIOS, *CONTROLS)})
        result = {"results": {name: {m: aggregate(runs, m, thresholds) for m in METHODS} for name, runs in groups.items()},
                  "fresh_runs": fresh}
        path = Path(".local/coordinator-regime-classifier-diagnostic-reproduced.json")
    result["thresholds"] = thresholds
    result["development"] = {m: status(dev, m, thresholds) for m in METHODS}
    result["holdout"] = {m: status(late, m, thresholds) for m in METHODS}
    save_report(result, path)
    print(json.dumps(result["results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
