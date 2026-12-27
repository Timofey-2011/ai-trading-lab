"""Compare directional forecast quality at fixed horizons on common virtual timestamps."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_virtual_range_direction import aggregate, directional_forecasts, measure
from scripts.audit_virtual_range_forecasts import evaluation_indices, stressed_moves
from scripts.audit_virtual_range_reversion import REVERSION
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


HORIZONS = (12, 24, 48)


def observations(windows):
    rows = {str(horizon): [] for horizon in HORIZONS}
    previous_market = None
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            range_ok &= stable(prices, market, settings=(168, .35))
            previous_market = market
        indices = evaluation_indices(first, last)
        if not len(indices) or len(np.arange(max(168, first-24*90), first-max(HORIZONS), 6)) < 70:
            continue
        eligible = range_ok[indices]
        for horizon in HORIZONS:
            prior = np.arange(max(168, first-24*90), first-horizon, 6)
            probabilities, ridge = directional_forecasts(indices, prior, features, prices, market.daily_vol, horizon=horizon)
            actual = prices[indices+horizon]-prices[indices]
            masks = {"all": np.ones_like(eligible), "stable_range": eligible, "large_prediction": eligible & (abs(ridge) >= .0065)}
            rows[str(horizon)].append({"month": month, **{name: measure(probabilities, actual, mask) for name, mask in masks.items()}})
    return rows


def grouped(runs):
    families = defaultdict(list)
    for run in runs:
        families[run["scenario"]].append(run["months"])
        families["all"].append(run["months"])
    return {family: {str(horizon): aggregate([row for run in records for row in run[str(horizon)]])
                     for horizon in HORIZONS} for family, records in families.items()}


def paired_brier_intervals(strata, *, trials=5000):
    """Resample common month or year blocks, keeping horizon comparisons paired."""
    rng = np.random.default_rng(1272101)
    summary = {}
    for horizon in map(str, HORIZONS):
        for comparison in ("neutral", "48"):
            data = []
            for blocks in strata:
                values = []
                for block in blocks:
                    left = [r["stable_range"] for r in block[horizon]]
                    right = left if comparison == "neutral" else [r["stable_range"] for r in block["48"]]
                    reference = "neutral" if comparison == "neutral" else "logistic"
                    values.append([sum(row["methods"]["logistic"]["brier_sum"] for row in left), sum(row["count"] for row in left),
                                   sum(row["methods"][reference]["brier_sum"] for row in right), sum(row["count"] for row in right)])
                values = np.asarray(values)
                choices = rng.integers(len(values), size=(trials, len(values)))
                data.append(values[choices].sum(axis=1))
            sums = np.sum(data, axis=0)
            valid = (sums[:, 1] > 0) & (sums[:, 3] > 0)
            samples = sums[valid, 0]/sums[valid, 1]-sums[valid, 2]/sums[valid, 3]
            summary[f"{horizon}_vs_{comparison}"] = np.quantile(samples, [.025, .975]).tolist() if len(samples) else None
    return summary


def add_intervals(report):
    historical = report["historical_months"]
    months = sorted({row["month"] for row in historical["48"] if row["month"] >= "2024-01"})
    historical_blocks = [{horizon: [row for row in historical[horizon] if row["month"] == month]
                          for horizon in map(str, HORIZONS)} for month in months]
    report["historical_stable_range_paired_95"] = paired_brier_intervals([historical_blocks])
    report["artificial_stable_range_paired_95"] = {}
    for name, runs in report["runs"].items():
        strata = defaultdict(list)
        for run in runs:
            strata[run["scenario"]].append(run["months"])
        report["artificial_stable_range_paired_95"][name] = paired_brier_intervals(list(strata.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    args = parser.parse_args()
    historical = observations(historical_windows())
    report = {"source": "archived and artificial virtual forecast observations", "horizons": HORIZONS,
              "historical": {horizon: aggregate([row for row in rows if row["month"] >= "2024-01"])
                             for horizon, rows in historical.items()}, "historical_months": historical,
              "artificial": {}, "runs": {}}
    start = 1274501 if args.fresh else 1272501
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
        report["artificial"][label] = grouped(runs)
        report["runs"][label] = runs
        print(label, {key: values["stable_range"]["logistic"] for key, values in report["artificial"][label]["all"].items()}, flush=True)
    add_intervals(report)
    path = Path(".local/virtual-range-horizons-fresh.json" if args.fresh else ".local/virtual-range-horizons.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
