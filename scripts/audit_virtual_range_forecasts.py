"""Evaluate the range model on non-overlapping virtual forecast observations."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_primary_synthetic_years import SCENARIOS as STANDARD, moves
from scripts.evaluate_range_forecast import forecast, predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS as IRREGULAR, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


HORIZON = 48
METHODS = ("zero", "historical_mean", "ridge")
NORMALIZED_METHODS = (*METHODS, "normalized", "normalized_half")
RELIABILITY_METHODS = (*NORMALIZED_METHODS, "adaptive_scale")
MULTISCALE_METHODS = (*RELIABILITY_METHODS, "long_scale", "consensus_scale", "uncertain_scale")
GROUPS = ("all", "stable_range", "outside_range", "large_prediction")


def evaluation_indices(first, last):
    # Keep both the forecast and its outcome inside the same month.
    return np.arange(first-1, last-HORIZON, HORIZON)


def errors(expected, actual, mask, *, methods=METHODS, past=None):
    result = {"count": int(mask.sum()), "absolute_actual_sum": float(np.abs(actual[mask]).sum()), "methods": {}}
    if past is not None:
        eligible = mask & (past != 0) & (actual != 0)
        result["reversal_count"] = int(eligible.sum())
        result["reversals"] = int(np.sum(eligible & (np.sign(past) != np.sign(actual))))
    for name in methods:
        value = expected[name][mask]
        realized = actual[mask]
        difference = value-realized
        directional = (value != 0) & (realized != 0)
        result["methods"][name] = {"squared_error": float(np.sum(difference**2)),
                                    "absolute_error": float(np.abs(difference).sum()),
                                    "direction_count": int(directional.sum()),
                                    "direction_correct": int(np.sum(directional & (np.sign(value) == np.sign(realized))))}
    return result


def combine(records, *, methods=METHODS):
    result = {}
    for group in GROUPS:
        rows = [record[group] for record in records]
        count = sum(row["count"] for row in rows)
        result[group] = {"count": count}
        if rows and "reversal_count" in rows[0]:
            reversal_count = sum(row["reversal_count"] for row in rows)
            result[group].update(reversal_count=reversal_count,
                                 reversal_fraction=sum(row["reversals"] for row in rows)/reversal_count if reversal_count else None)
        for name in methods:
            if count:
                direction_count = sum(row["methods"][name]["direction_count"] for row in rows)
                result[group][name] = {"rmse_bp": float(1e4*np.sqrt(sum(row["methods"][name]["squared_error"] for row in rows)/count)),
                                       "mae_bp": 1e4*sum(row["methods"][name]["absolute_error"] for row in rows)/count,
                                       "direction_count": direction_count,
                                       "direction_accuracy": sum(row["methods"][name]["direction_correct"] for row in rows)/direction_count if direction_count else None}
    return result


def normalized_forecast(indices, prior, features, prices, volatility, *, horizon=HORIZON):
    """Predict a volatility-normalized target using completed observations."""
    scale = np.maximum(volatility, .004)
    target = np.clip(prices[prior+horizon]-prices[prior], -.15, .15)/scale[prior]
    columns = features.shape[-1]
    model = make_pipeline(StandardScaler(), Ridge(alpha=100))
    model.fit(features[prior].reshape(-1, columns), target.reshape(-1))
    return model.predict(features[indices].reshape(-1, columns)).reshape(features[indices].shape[:2])*scale[indices]


def stressed_moves(rng, hours, month, drift, noise, *, generator):
    """Scale complete artificial movement paths, preserving their dependence structure."""
    changes, gaps = generator(rng, hours, month, drift, noise)
    return 2.5*changes, 2.5*gaps


def reliability_scale(completed, *, months=3):
    """Shrink a forecast using only earlier completed, normalized forecast pairs."""
    if not completed:
        return 0.
    pairs = np.concatenate(completed[-months:], axis=0)
    if len(pairs) < 12:
        return 0.
    predicted, actual = pairs.T
    strength = float(np.dot(predicted, predicted))
    return float(np.clip(np.dot(predicted, actual)/(strength+1.), 0., 1.))


def uncertainty_scale(completed):
    """Use monthly clusters to reduce confidence in noisy historical agreement."""
    blocks = [block for block in completed[-12:] if len(block)]
    if len(blocks) < 6 or sum(map(len, blocks)) < 30:
        return 0.
    products = np.asarray([np.dot(block[:, 0], block[:, 1]) for block in blocks])
    strength = sum(np.dot(block[:, 0], block[:, 0]) for block in blocks)
    uncertainty = 1.96*np.std(products, ddof=1)*np.sqrt(len(blocks))
    return float(np.clip((products.sum()-uncertainty)/(strength+1.), 0., 1.))


def observations(windows, *, normalized=False, reliability=False, multiscale=False):
    previous_market = None
    rows = []
    completed = []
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
        predicted = forecast(indices, features, prices, first, HORIZON)
        actual = prices[indices+HORIZON]-prices[indices]
        past = prices[indices]-prices[indices-HORIZON]
        baseline = np.clip(prices[prior+HORIZON]-prices[prior], -.15, .15).mean(axis=0)
        expected = {"zero": np.zeros_like(predicted), "historical_mean": np.broadcast_to(baseline, predicted.shape),
                    "ridge": predicted}
        methods = METHODS
        if normalized or reliability or multiscale:
            adjusted = normalized_forecast(indices, prior, features, prices, market.daily_vol)
            expected.update(normalized=adjusted, normalized_half=.5*adjusted)
            methods = NORMALIZED_METHODS
        eligible = range_ok[indices]
        masks = {"all": np.ones_like(eligible), "stable_range": eligible, "outside_range": ~eligible,
                 "large_prediction": eligible & (abs(predicted) >= .0065)}
        row = {"month": month}
        if reliability or multiscale:
            weight = reliability_scale(completed)
            expected["adaptive_scale"] = weight*adjusted
            methods = RELIABILITY_METHODS
            row["reliability_weight"] = weight
            if multiscale:
                long_weight = reliability_scale(completed, months=12)
                consensus_weight = min(weight, long_weight)
                uncertain_weight = uncertainty_scale(completed)
                expected.update(long_scale=long_weight*adjusted, consensus_scale=consensus_weight*adjusted,
                                uncertain_scale=uncertain_weight*adjusted)
                methods = MULTISCALE_METHODS
                row.update(long_weight=long_weight, consensus_weight=consensus_weight, uncertain_weight=uncertain_weight)
            scale = np.maximum(market.daily_vol[indices], .004)[eligible]
            # Every horizon ends inside this month. Append only after its predictions are fixed.
            completed.append(np.column_stack((adjusted[eligible]/scale, actual[eligible]/scale)))
        rows.append({**row, **{name: errors(expected, actual, mask, methods=methods, past=past) for name, mask in masks.items()}})
    return rows


def groups(runs, *, methods=METHODS):
    families = defaultdict(list)
    for run in runs:
        families[run["scenario"]].extend(run["months"])
        families["all"].extend(run["months"])
    return {name: combine(rows, methods=methods) for name, rows in families.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second synthetic group.")
    parser.add_argument("--normalized-study", action="store_true", help="Compare normalized forecasts and higher-volatility artificial controls.")
    args = parser.parse_args()
    methods = NORMALIZED_METHODS if args.normalized_study else METHODS
    observe = partial(observations, normalized=args.normalized_study)
    history = observe(historical_windows())
    standard_first = 1234501 if args.fresh else 1232501
    irregular_first = 1235601 if args.fresh else 1233601
    if args.normalized_study:
        standard_first = 1240501 if args.fresh else 1238501
        irregular_first = 1241601 if args.fresh else 1239601
    standard, irregular = [], []
    for index, (name, (quarters, noise, relative)) in enumerate(STANDARD.items()):
        regimes = [(name, drift/730, noise, .00006*np.sign(drift)) for drift in quarters for _ in range(3)]
        for seed in range(standard_first+100*index, standard_first+100*index+4):
            generator = partial(moves, scenario=name, relative=relative)
            if args.normalized_study:
                generator = partial(stressed_moves, generator=generator)
            data = study_data(fictional_contracts(seed=seed, regimes=regimes,
                                                 generate_moves=generator, warmup_days=45))
            standard.append({"scenario": name, "seed": seed, "months": observe([(data, None, *month) for month in periods(data[0], YEAR)])})
        print("Completed", name, flush=True)
    for index, name in enumerate(IRREGULAR):
        for seed in range(irregular_first+100*index, irregular_first+100*index+4):
            generator = partial(irregular_moves, scenario=name)
            if args.normalized_study:
                generator = partial(stressed_moves, generator=generator)
            data = study_data(fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12,
                                                 generate_moves=generator, warmup_days=45))
            irregular.append({"scenario": name, "seed": seed, "months": observe([(data, None, *month) for month in periods(data[0], YEAR)])})
        print("Completed", name, flush=True)
    report = {"source": "archived and artificial virtual price observations", "horizon_hours": HORIZON,
              "historical": {"full": combine(history, methods=methods), "later": combine([row for row in history if row["month"] >= "2024-01"], methods=methods)},
              "standard": groups(standard, methods=methods), "irregular": groups(irregular, methods=methods), "historical_months": history,
              "standard_runs": standard, "irregular_runs": irregular}
    path = Path(".local/virtual-range-forecast-audit-fresh.json" if args.fresh else ".local/virtual-range-forecast-audit.json")
    if args.normalized_study:
        report["artificial_movement_scale"] = 2.5
        path = Path(".local/virtual-range-normalized-fresh.json" if args.fresh else ".local/virtual-range-normalized.json")
    save_report(report, path)
    for name, group in (("historical_later", report["historical"]["later"]), ("standard", report["standard"]["all"]),
                        ("irregular", report["irregular"]["all"])):
        print(name, group, flush=True)


if __name__ == "__main__":
    main()
