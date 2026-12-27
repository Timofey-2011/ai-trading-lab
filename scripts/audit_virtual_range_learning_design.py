"""Compare training history composition and model families for virtual forecast diagnostics."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from scripts.audit_virtual_range_direction import aggregate, fit_directional_probability, measure
from scripts.audit_virtual_range_feature_groups import intervals
from scripts.audit_virtual_range_forecasts import stressed_moves
from scripts.audit_virtual_range_horizon_phases import phase_indices
from scripts.audit_virtual_range_reversion import REVERSION
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


HORIZON = 12
BASE = ("neutral", "full", "full_half")
HISTORY_METHODS = (*BASE, "short_history", "long_history", "range_specific", "range_mixture")
MODEL_METHODS = (*BASE, "linear_regularized", "quadratic", "quadratic_half", "shallow_boost", "shallow_boost_half")


def training_indices(first, days):
    return np.arange(max(168, first-24*days), first-HORIZON, HORIZON)


def fit_history(features, prices, indices, first, days, *, eligible=None):
    prior = training_indices(first, days)
    targets = prices[prior+HORIZON]-prices[prior]
    if eligible is not None:
        targets = np.where(eligible[prior], targets, 0.)
    return fit_directional_probability(features[prior], targets, features[indices])[0]


def history_forecasts(features, prices, indices, first, eligible):
    full = fit_history(features, prices, indices, first, 90)
    prior = training_indices(first, 90)
    count = int(np.count_nonzero(eligible[prior]))
    specific = fit_history(features, prices, indices, first, 90, eligible=eligible) if count >= 30 else full
    result = {"neutral": np.full_like(full, .5), "full": full, "full_half": (full+.5)/2,
              "short_history": fit_history(features, prices, indices, first, 30),
              "long_history": fit_history(features, prices, indices, first, 180),
              "range_specific": specific, "range_mixture": (specific+full)/2}
    return result, count


def probability(model, training, target, queries):
    columns = training.shape[-1]
    x = training.reshape(-1, columns)
    y = (target > 0).reshape(-1)
    valid = target.reshape(-1) != 0
    if np.unique(y[valid]).size < 2:
        return np.full(queries.shape[:2], (np.count_nonzero(y & valid)+2)/(valid.sum()+4))
    model.fit(x[valid], y[valid])
    return model.predict_proba(queries.reshape(-1, columns))[:, 1].reshape(queries.shape[:2])


def nonlinear_forecasts(features, prices, indices, first):
    prior = training_indices(first, 90)
    training = features[prior]
    queries = features[indices]
    target = prices[prior+HORIZON]-prices[prior]
    full, _ = fit_directional_probability(training, target, queries)
    linear, _ = fit_directional_probability(training, target, queries, penalty=30.)
    classifier = LogisticRegression()
    classifier.set_params(**({"alpha": 30.} if "alpha" in classifier.get_params() else {"C": 1/30}))
    quadratic = make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), classifier)
    booster = HistGradientBoostingClassifier(max_iter=24, max_depth=2, max_leaf_nodes=5, min_samples_leaf=40,
                                              learning_rate=.07, l2_regularization=10., early_stopping=False, random_state=1300101)
    polynomial_probability = probability(quadratic, training, target, queries)
    boosted_probability = probability(booster, training, target, queries)
    return {"neutral": np.full_like(full, .5), "full": full, "full_half": (full+.5)/2,
            "linear_regularized": linear, "quadratic": polynomial_probability, "quadratic_half": (polynomial_probability+.5)/2,
            "shallow_boost": boosted_probability, "shallow_boost_half": (boosted_probability+.5)/2}


def observations(windows, *, experiment):
    rows = []
    previous_market = None
    methods = HISTORY_METHODS if experiment == "history" else MODEL_METHODS
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            range_ok &= stable(prices, market, settings=(168, .35))
            # Use the same previously examined local features in every comparison.
            local = features[..., [0, 1, 2, 3, 4, 9]]
            previous_market = market
        indices, _ = phase_indices(first, last)
        if len(training_indices(first, 90)) < 70 or not len(indices):
            continue
        row = {"month": month}
        if experiment == "history":
            predictions, count = history_forecasts(local, prices, indices, first, range_ok)
            row["range_training_count"] = count
            row["training_counts"] = {str(days): len(training_indices(first, days))*local.shape[1] for days in (30, 90, 180)}
        else:
            predictions = nonlinear_forecasts(local, prices, indices, first)
        actual = prices[indices+HORIZON]-prices[indices]
        eligible = range_ok[indices]
        masks = {"all": np.ones_like(eligible), "stable_range": eligible, "large_prediction": eligible & (abs(predictions["full"]-.5) >= .1)}
        rows.append({**row, **{name: measure(predictions, actual, mask, methods=methods) for name, mask in masks.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("history", "model"), default="history")
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    args = parser.parse_args()
    methods = HISTORY_METHODS if args.experiment == "history" else MODEL_METHODS
    observe = partial(observations, experiment=args.experiment)
    historical = observe(historical_windows())
    early = [row for row in historical if row["month"] < "2024-01"]
    late = [row for row in historical if row["month"] >= "2024-01"]
    report = {"experiment": args.experiment, "scope": "virtual forecasts on completed, non-overlapping 12-hour training outcomes",
              "historical": {"early": aggregate(early, methods=methods), "later": aggregate(late, methods=methods)},
              "historical_intervals": intervals([[row] for row in late], methods=methods), "historical_months": historical,
              "artificial": {}, "runs": {}}
    start = (1306501 if args.fresh else 1304501) if args.experiment == "model" else (1302501 if args.fresh else 1300501)
    for label, bounds in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=bounds))
            for seed in range(start+index*100, start+index*100+3):
                contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                               generate_moves=generator, warmup_days=45)
                data = study_data(contracts)
                runs.append({"scenario": scenario, "seed": seed,
                             "months": observe([(data, None, *month) for month in periods(data[0], YEAR)])})
        families = defaultdict(list)
        for run in runs:
            families[run["scenario"]].extend(run["months"])
            families["all"].extend(run["months"])
        report["runs"][label] = runs
        report["artificial"][label] = {"scores": {name: aggregate(rows, methods=methods) for name, rows in families.items()},
                                      "intervals": intervals([run["months"] for run in runs], methods=methods)}
        print("Completed", args.experiment, label, flush=True)
    suffix = "-fresh" if args.fresh else ""
    save_report(report, Path(f".local/virtual-range-learning-{args.experiment}{suffix}.json"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
