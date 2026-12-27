"""Test label-overlap sensitivity of virtual directional probability models."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_virtual_range_direction import directional_probability, measure, aggregate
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


HORIZONS = (12, 48)
METHODS = ("neutral", "dense", "dense_regularized", "block_average", "block_half")


def training_blocks(prior, horizon):
    prior = np.asarray(prior)
    if horizon % 6 or not len(prior) or np.any(np.diff(prior) != 6):
        raise ValueError("Training labels require a uniform six-hour grid and compatible horizon")
    phases = horizon//6
    return [prior[offset::phases] for offset in range(phases)]


def forecasts(indices, prior, features, prices, horizon):
    blocks = training_blocks(prior, horizon)
    dense, _ = directional_probability(indices, prior, features, prices, horizon=horizon)
    regularized, _ = directional_probability(indices, prior, features, prices, horizon=horizon, penalty=10.*len(blocks))
    estimates = [directional_probability(indices, block, features, prices, horizon=horizon)[0] for block in blocks]
    average = np.mean(estimates, axis=0)
    return {"neutral": np.full(dense.shape, .5), "dense": dense, "dense_regularized": regularized,
            "block_average": average, "block_half": (average+.5)/2}


def observations(windows):
    result = []
    previous_market = None
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            range_ok &= stable(prices, market, settings=(168, .35))
            previous_market = market
        indices, _ = phase_indices(first, last)
        if not len(indices) or len(np.arange(max(168, first-24*90), first-max(HORIZONS), 6)) < 70:
            continue
        eligible = range_ok[indices]
        row = {"month": month, "horizons": {}}
        for horizon in HORIZONS:
            prior = np.arange(max(168, first-24*90), first-horizon, 6)
            probability = forecasts(indices, prior, features, prices, horizon)
            actual = prices[indices+horizon]-prices[indices]
            # At 48 hours adjacent evaluation offsets overlap. Report them in month/year blocks.
            masks = {"all": np.ones_like(eligible), "stable_range": eligible, "large_prediction": eligible & (abs(probability["dense"]-.5) >= .1)}
            row["horizons"][str(horizon)] = {name: measure(probability, actual, mask, methods=METHODS) for name, mask in masks.items()}
            row["horizons"][str(horizon)]["training_phase_sizes"] = [len(block) for block in training_blocks(prior, horizon)]
        result.append(row)
    return result


def summarize(rows):
    return {str(horizon): aggregate([row["horizons"][str(horizon)] for row in rows], methods=METHODS) for horizon in HORIZONS}


def paired_stable_intervals(blocks, *, trials=5000):
    rng = np.random.default_rng(1282001)
    result = {}
    for horizon in map(str, HORIZONS):
        counts = np.asarray([sum(row["horizons"][horizon]["stable_range"]["count"] for row in block) for block in blocks])
        selections = rng.integers(len(blocks), size=(trials, len(blocks)))
        denominators = counts[selections].sum(axis=1)
        result[horizon] = {}
        for candidate in ("dense_regularized", "block_average", "block_half"):
            result[horizon][candidate] = {}
            for reference in ("dense", "neutral"):
                differences = np.asarray([sum(row["horizons"][horizon]["stable_range"]["methods"][candidate]["brier_sum"]-
                                              row["horizons"][horizon]["stable_range"]["methods"][reference]["brier_sum"] for row in block)
                                          for block in blocks])
                values = differences[selections].sum(axis=1)[denominators > 0]/denominators[denominators > 0]
                result[horizon][candidate][reference] = np.quantile(values, [.025, .975]).tolist() if len(values) else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    args = parser.parse_args()
    history = observations(historical_windows())
    late = [row for row in history if row["month"] >= "2024-01"]
    report = {"scope": "virtual forecasts only; 48-hour evaluation horizons overlap across offsets; intervals resample complete months or years",
              "historical": summarize(late), "historical_intervals": paired_stable_intervals([[row] for row in late]),
              "historical_months": history, "artificial": {}, "runs": {}}
    start = 1286501 if args.fresh else 1284501
    for label, bounds in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=bounds))
            for seed in range(start+index*100, start+index*100+3):
                contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                               generate_moves=generator, warmup_days=45)
                data = study_data(contracts)
                runs.append({"scenario": scenario, "seed": seed,
                             "months": observations([(data, None, *month) for month in periods(data[0], YEAR)])})
        families = defaultdict(list)
        for run in runs:
            families[run["scenario"]].extend(run["months"])
            families["all"].extend(run["months"])
        report["runs"][label] = runs
        report["artificial"][label] = {"scores": {name: summarize(rows) for name, rows in families.items()},
                                      "intervals": paired_stable_intervals([run["months"] for run in runs])}
        print("Completed", label, flush=True)
    path = Path(".local/virtual-range-block-training-fresh.json" if args.fresh else ".local/virtual-range-block-training.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
