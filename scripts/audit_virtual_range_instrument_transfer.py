"""Evaluate transfer of virtual normalized forecasts across held-out instruments."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.audit_virtual_range_forecasts import HORIZON, combine, errors, evaluation_indices, stressed_moves
from scripts.audit_virtual_range_reversion import REVERSION
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import PAIRS, YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


METHODS = ("zero", "pooled", "single", "held_out")
PARTIAL_METHODS = (*METHODS, "partial_pool", "equal_blend")


def fit_predict(train_features, targets, query_features):
    columns = train_features.shape[-1]
    model = make_pipeline(StandardScaler(), Ridge(alpha=100))
    model.fit(train_features.reshape(-1, columns), targets.reshape(-1))
    return model.predict(query_features.reshape(-1, columns)).reshape(query_features.shape[:-1])


def partial_pool_predict(train_features, targets, query_features):
    """Share the global fit while penalizing instrument-specific deviations more strongly."""
    columns = train_features.shape[-1]
    pairs = train_features.shape[1]
    scaler = StandardScaler().fit(train_features.reshape(-1, columns))

    def design(features):
        z = scaler.transform(features.reshape(-1, columns))
        identity = np.tile(np.eye(pairs), (features.shape[0], 1))
        interactions = (z[:, None, :]*identity[:, :, None]).reshape(len(z), -1)
        return np.column_stack((z, .25*identity, .25*interactions))

    model = Ridge(alpha=100).fit(design(train_features), targets.reshape(-1))
    return model.predict(design(query_features)).reshape(query_features.shape[:-1])


def transfer_forecasts(indices, prior, features, prices, volatility, *, partial_pool=False):
    scale = np.maximum(volatility, .004)
    targets = np.clip(prices[prior+HORIZON]-prices[prior], -.15, .15)/scale[prior]
    training = features[prior]
    queries = features[indices]
    pooled = fit_predict(training, targets, queries)*scale[indices]
    single = np.empty_like(pooled)
    transferred = np.empty_like(pooled)
    for pair in range(prices.shape[1]):
        others = np.arange(prices.shape[1]) != pair
        single[:, pair] = fit_predict(training[:, pair], targets[:, pair], queries[:, pair])*scale[indices, pair]
        transferred[:, pair] = fit_predict(training[:, others], targets[:, others], queries[:, pair])*scale[indices, pair]
    result = {"zero": np.zeros_like(pooled), "pooled": pooled, "single": single, "held_out": transferred}
    if partial_pool:
        result.update(partial_pool=partial_pool_predict(training, targets, queries)*scale[indices],
                      equal_blend=(pooled+single)/2)
    return result


def observations(windows, *, partial_pool=False):
    previous_market = None
    rows = []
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
        expected = transfer_forecasts(indices, prior, features, prices, market.daily_vol, partial_pool=partial_pool)
        methods = PARTIAL_METHODS if partial_pool else METHODS
        actual = prices[indices+HORIZON]-prices[indices]
        eligible = range_ok[indices]
        masks = {"all": np.ones_like(eligible), "stable_range": eligible, "outside_range": ~eligible,
                 "large_prediction": eligible & (abs(expected["pooled"]) >= .0065)}
        row = {"month": month, "pairs": {}}
        for pair, name in enumerate(PAIRS):
            row["pairs"][name] = {group: errors(expected, actual, mask & (np.arange(len(PAIRS)) == pair), methods=methods)
                                  for group, mask in masks.items()}
        row["pairs"]["all"] = {group: errors(expected, actual, mask, methods=methods) for group, mask in masks.items()}
        rows.append(row)
    return rows


def by_pair(rows, *, methods=METHODS):
    return {name: combine([row["pairs"][name] for row in rows], methods=methods) for name in (*PAIRS, "all")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    parser.add_argument("--partial-pool", action="store_true", help="Evaluate partial pooling on new paths.")
    args = parser.parse_args()
    methods = PARTIAL_METHODS if args.partial_pool else METHODS
    observe = partial(observations, partial_pool=args.partial_pool)
    history = observe(historical_windows())
    results = {}
    runs_by_process = {}
    start = 1262501 if args.fresh else 1260501
    if args.partial_pool:
        start = 1266501 if args.fresh else 1264501
    for label, bounds in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=bounds))
            for seed in range(start+index*100, start+index*100+4):
                contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                               generate_moves=generator, warmup_days=45)
                data = study_data(contracts)
                runs.append({"scenario": scenario, "seed": seed,
                             "months": observe([(data, None, *month) for month in periods(data[0], YEAR)])})
        results[label] = by_pair([row for run in runs for row in run["months"]], methods=methods)
        runs_by_process[label] = runs
        print(label, results[label]["all"]["stable_range"], flush=True)
    report = {"source": "archived and artificial virtual forecasts", "scope": "Held-out target labels excluded; contemporaneously available cross-instrument features retained.",
              "historical": by_pair([row for row in history if row["month"] >= "2024-01"], methods=methods),
              "historical_months": history, "artificial": results, "runs": runs_by_process}
    path = Path(".local/virtual-range-instrument-transfer-fresh.json" if args.fresh else ".local/virtual-range-instrument-transfer.json")
    if args.partial_pool:
        path = Path(".local/virtual-range-partial-pool-fresh.json" if args.fresh else ".local/virtual-range-partial-pool.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
