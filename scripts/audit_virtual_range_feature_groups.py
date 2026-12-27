"""Evaluate feature-group contribution and a permuted-label control on virtual forecasts."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag, rolling_mean
from scripts.audit_virtual_range_direction import aggregate, fit_directional_probability, measure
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
FEATURE_GROUPS = {"without_short": (0, 1), "without_long": (2, 3, 4),
                  "without_market": (5, 6, 7, 8), "without_pressure": (9,)}
METHODS = ("neutral", "full", "full_half", *FEATURE_GROUPS, "permuted")
RELATIVE_METHODS = (*METHODS, "relative_market", "relative_peer", "local_distribution", "combined_relative")


def alternative_features(features, prices):
    local = np.concatenate((features[..., :5], features[..., 9:10]), axis=-1)
    relative_market = features[..., 1:5]-features[..., 5:9]
    relative_peer = features[..., :5]-features[..., :5].mean(axis=1, keepdims=True)
    distribution = []
    for window in (48, 168):
        mean = rolling_mean(prices, window)
        variance = np.maximum(rolling_mean(prices**2, window)-mean**2, 1e-8)
        distribution.append(np.clip((prices-mean)/np.sqrt(variance), -6., 6.))
    change = prices-lag(prices, 1)
    path = rolling_mean(abs(change), 48)*48
    efficiency = abs(prices-lag(prices, 48))/np.maximum(path, 1e-10)
    ratio = np.sqrt(rolling_mean(change**2, 24)/np.maximum(rolling_mean(change**2, 168), 1e-10))
    distribution = np.stack((*distribution, np.clip(efficiency, 0., 1.), np.clip(ratio, 0., 5.)), axis=-1)
    return {"relative_market": np.concatenate((local, relative_market), axis=-1),
            "relative_peer": np.concatenate((local, relative_peer), axis=-1),
            "local_distribution": np.concatenate((local, distribution), axis=-1),
            "combined_relative": np.concatenate((local, relative_peer, distribution), axis=-1)}


def forecasts(indices, prior, features, prices, *, seed, alternatives=None):
    training = features[prior]
    query = features[indices]
    target = prices[prior+HORIZON]-prices[prior]
    full, _ = fit_directional_probability(training, target, query)
    estimates = {"neutral": np.full(full.shape, .5), "full": full, "full_half": (full+.5)/2}
    for label, excluded in FEATURE_GROUPS.items():
        selected = np.ones(features.shape[-1], dtype=bool)
        selected[list(excluded)] = False
        estimates[label], _ = fit_directional_probability(training[..., selected], target, query[..., selected])
    # Shuffle completed time blocks together across assets to preserve cross-sectional outcomes.
    shuffled = target[np.random.default_rng(seed).permutation(len(target))]
    estimates["permuted"], _ = fit_directional_probability(training, shuffled, query)
    for label, inputs in (alternatives or {}).items():
        estimates[label], _ = fit_directional_probability(inputs[prior], target, inputs[indices])
    return estimates


def observations(windows, *, relative=False):
    rows = []
    previous_market = None
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            range_ok &= stable(prices, market, settings=(168, .35))
            alternatives = alternative_features(features, prices) if relative else None
            previous_market = market
        indices, _ = phase_indices(first, last)
        prior = np.arange(max(168, first-24*90), first-HORIZON, HORIZON)
        if len(prior) < 70 or not len(indices):
            continue
        estimate = forecasts(indices, prior, features, prices, seed=int(month.replace("-", "")), alternatives=alternatives)
        actual = prices[indices+HORIZON]-prices[indices]
        eligible = range_ok[indices]
        masks = {"all": np.ones_like(eligible), "stable_range": eligible, "large_prediction": eligible & (abs(estimate["full"]-.5) >= .1)}
        methods = RELATIVE_METHODS if relative else METHODS
        rows.append({"month": month, **{name: measure(estimate, actual, mask, methods=methods) for name, mask in masks.items()}})
    return rows


def intervals(blocks, *, trials=5000, methods=METHODS):
    counts = np.asarray([sum(row["stable_range"]["count"] for row in block) for block in blocks])
    rng = np.random.default_rng(1288101)
    selections = rng.integers(len(blocks), size=(trials, len(blocks)))
    denominators = counts[selections].sum(axis=1)
    valid = denominators > 0
    result = {}
    for candidate in methods[1:]:
        result[candidate] = {}
        for reference in ("neutral", "full"):
            difference = np.asarray([sum(row["stable_range"]["methods"][candidate]["brier_sum"]-
                                         row["stable_range"]["methods"][reference]["brier_sum"] for row in block) for block in blocks])
            samples = difference[selections].sum(axis=1)[valid]/denominators[valid]
            result[candidate][reference] = np.quantile(samples, [.025, .975]).tolist() if len(samples) else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    parser.add_argument("--relative-study", action="store_true", help="Compare alternative relative and distributional features on new paths.")
    args = parser.parse_args()
    methods = RELATIVE_METHODS if args.relative_study else METHODS
    observe = partial(observations, relative=args.relative_study)
    history = observe(historical_windows())
    early = [row for row in history if row["month"] < "2024-01"]
    late = [row for row in history if row["month"] >= "2024-01"]
    report = {"scope": "12-hour virtual forecast errors; training labels and evaluation windows do not overlap within each series",
              "historical": {"early": aggregate(early, methods=methods), "later": aggregate(late, methods=methods)},
              "historical_intervals": intervals([[row] for row in late], methods=methods), "historical_months": history,
              "artificial": {}, "runs": {}}
    start = 1292501 if args.fresh else 1290501
    if args.relative_study:
        start = 1296501 if args.fresh else 1294501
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
        print("Completed", label, flush=True)
    path = Path(".local/virtual-range-feature-groups-fresh.json" if args.fresh else ".local/virtual-range-feature-groups.json")
    if args.relative_study:
        path = Path(".local/virtual-range-relative-features-fresh.json" if args.fresh else ".local/virtual-range-relative-features.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
