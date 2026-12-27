"""Compare directional probability and continuous prediction on virtual observations."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.audit_virtual_range_forecasts import HORIZON, evaluation_indices, normalized_forecast, stressed_moves
from scripts.audit_virtual_range_reversion import REVERSION
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


METHODS = ("neutral", "frequency", "logistic", "logistic_half", "ridge_direction")
GROUPS = ("all", "stable_range", "large_prediction")


def directional_probability(indices, prior, features, prices, *, horizon=HORIZON, penalty=10.):
    target = prices[prior+horizon]-prices[prior]
    return fit_directional_probability(features[prior], target, features[indices], penalty=penalty)


def fit_directional_probability(training, target, queries, *, penalty=10.):
    columns = training.shape[-1]
    x = training.reshape(-1, columns)
    y = (target > 0).reshape(-1)
    valid = target.reshape(-1) != 0
    base = (np.count_nonzero(y & valid)+2)/(np.count_nonzero(valid)+4)
    shape = queries.shape[:2]
    if np.unique(y[valid]).size > 1:
        classifier = LogisticRegression()
        classifier.set_params(**({"alpha": penalty} if "alpha" in classifier.get_params() else {"C": 1/penalty}))
        model = make_pipeline(StandardScaler(), classifier)
        model.fit(x[valid], y[valid])
        probability = model.predict_proba(queries.reshape(-1, columns))[:, 1].reshape(shape)
    else:
        probability = np.full(shape, base)
    return probability, base


def directional_forecasts(indices, prior, features, prices, volatility, *, horizon=HORIZON):
    probability, base = directional_probability(indices, prior, features, prices, horizon=horizon)
    ridge = normalized_forecast(indices, prior, features, prices, volatility, horizon=horizon)
    shape = ridge.shape
    return {"neutral": np.full(shape, .5), "frequency": np.full(shape, base), "logistic": probability,
            "logistic_half": (probability+.5)/2, "ridge_direction": np.sign(ridge)}, ridge


def measure(predictions, actual, mask, *, methods=METHODS):
    valid = mask & (actual != 0)
    outcome = actual[valid] > 0
    result = {"count": int(valid.sum()), "positive": int(outcome.sum()), "methods": {}}
    for name in methods:
        values = predictions[name][valid]
        if name == "ridge_direction":
            active = values != 0
            correct = np.count_nonzero(active & ((values > 0) == outcome))
            result["methods"][name] = {"correct": int(correct), "count": int(active.sum()), "brier_sum": None}
        else:
            active = values != .5
            correct = np.count_nonzero(active & ((values > .5) == outcome))
            result["methods"][name] = {"correct": int(correct), "count": int(active.sum()),
                                       "brier_sum": float(np.sum((values-outcome)**2))}
    return result


def aggregate(records, *, methods=METHODS):
    result = {}
    for group in GROUPS:
        rows = [row[group] for row in records]
        count = sum(row["count"] for row in rows)
        result[group] = {"count": count}
        if not count:
            continue
        for name in methods:
            entries = [row["methods"][name] for row in rows]
            direction_count = sum(entry["count"] for entry in entries)
            result[group][name] = {"direction_count": direction_count,
                                   "accuracy": sum(entry["correct"] for entry in entries)/direction_count if direction_count else None,
                                   "brier": sum(entry["brier_sum"] for entry in entries)/count if name != "ridge_direction" else None}
    return result


def observations(windows):
    result = []
    previous_market = None
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            range_ok &= stable(prices, market, settings=(168, .35))
            previous_market = market
        indices = evaluation_indices(first, last)
        prior = np.arange(max(168, first-24*90), first-HORIZON, 6)
        if len(prior) < 70 or not len(indices):
            continue
        probabilities, ridge = directional_forecasts(indices, prior, features, prices, market.daily_vol)
        actual = prices[indices+HORIZON]-prices[indices]
        eligible = range_ok[indices]
        masks = {"all": np.ones_like(eligible), "stable_range": eligible, "large_prediction": eligible & (abs(ridge) >= .0065)}
        result.append({"month": month, **{name: measure(probabilities, actual, mask) for name, mask in masks.items()}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    args = parser.parse_args()
    historical = observations(historical_windows())
    results = {}
    runs_by_process = {}
    start = 1270501 if args.fresh else 1268501
    for label, bounds in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=bounds))
            for seed in range(start+index*100, start+index*100+4):
                contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                               generate_moves=generator, warmup_days=45)
                data = study_data(contracts)
                runs.append({"scenario": scenario, "seed": seed,
                             "months": observations([(data, None, *month) for month in periods(data[0], YEAR)])})
        families = defaultdict(list)
        for run in runs:
            families[run["scenario"]].extend(run["months"])
            families["all"].extend(run["months"])
        results[label] = {name: aggregate(rows) for name, rows in families.items()}
        runs_by_process[label] = runs
        print(label, results[label]["all"]["stable_range"], flush=True)
    report = {"source": "archived and artificial virtual forecasts", "historical": aggregate([r for r in historical if r["month"] >= "2024-01"]),
              "historical_months": historical, "artificial": results, "runs": runs_by_process}
    path = Path(".local/virtual-range-direction-fresh.json" if args.fresh else ".local/virtual-range-direction.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
