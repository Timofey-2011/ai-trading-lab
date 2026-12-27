"""Evaluate simultaneous virtual prediction intervals for correlated instruments."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from lab.intraday_evolution import lag, rolling_mean

from scripts.audit_virtual_range_horizon_phases import phase_indices
from scripts.audit_virtual_range_uncertainty import bounds, conformal_radius, interval_blend, robust_volatility
from scripts.audit_virtual_uncertainty_extremes import clustered_extremes
from scripts.audit_virtual_uncertainty_instruments import heterogeneous
from scripts.audit_virtual_uncertainty_repeated import SCALES, movement
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import predictors
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


LEVELS = (.9, .95)
METHODS = ("marginal", "bonferroni", "joint")


def joint_radius(residuals, level):
    return conformal_radius(np.max(abs(residuals), axis=1), level)


def joint_measure(lower, upper, actual):
    inside = (lower <= actual) & (actual <= upper)
    return {"count": len(actual), "all_inside": int(np.count_nonzero(inside.all(axis=1))),
            "multiple_misses": int(np.count_nonzero((~inside).sum(axis=1) >= 2)),
            "width_sum": float((upper-lower).mean(axis=1).sum())}


def observations(windows):
    previous_market = None
    completed = []
    joint_completed = []
    rows = []
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, _ = predictors(data)
            slow_scale = np.maximum(market.daily_vol, .004)
            fast_scale = np.maximum(np.sqrt(24*rolling_mean((prices-lag(prices, 1))**2, 24)), .004)
            robust_scale = robust_volatility(prices)
            previous_market = market
        indices, _ = phase_indices(first, last)
        prior = np.arange(max(168, first-24*90), first-12, 12)
        if len(prior) < 70 or not len(indices):
            continue
        adjusted_levels = tuple(1-(1-level)/prices.shape[1] for level in LEVELS)
        estimates, center = bounds(indices, prior, prices, features, market.daily_vol, completed,
                                   fast_scale=fast_scale, robust_scale=robust_scale, mix=True, levels=(*LEVELS, *adjusted_levels))
        actual = prices[indices+12]-prices[indices]
        past = prices[prior+12]-prices[prior]
        if joint_completed:
            earlier = np.concatenate(joint_completed[-3:], axis=0)
        else:
            earlier = np.stack((past/slow_scale[prior], past/robust_scale[prior]), axis=-1)
        row = {"month": month, "levels": {}}
        for level, adjusted in zip(LEVELS, adjusted_levels, strict=True):
            slow_radius = joint_radius(earlier[..., 0], level)
            robust_radius = joint_radius(earlier[..., 1], level)
            joint = interval_blend((-slow_radius*slow_scale[indices], slow_radius*slow_scale[indices]),
                                   (-robust_radius*robust_scale[indices], robust_radius*robust_scale[indices]),
                                   slow_scale[indices], robust_scale[indices])
            candidates = {"marginal": estimates[str(level)]["robust_blend"],
                          "bonferroni": estimates[str(adjusted)]["robust_blend"], "joint": joint}
            row["levels"][str(level)] = {name: joint_measure(*interval, actual) for name, interval in candidates.items()}
        completed.append(np.column_stack((abs(actual/slow_scale[indices]).reshape(-1), abs((actual-center)/slow_scale[indices]).reshape(-1),
                                          abs(actual/fast_scale[indices]).reshape(-1), abs(actual/robust_scale[indices]).reshape(-1))))
        joint_completed.append(np.stack((actual/slow_scale[indices], actual/robust_scale[indices]), axis=-1))
        rows.append(row)
    return rows


def summarize(rows):
    result = {}
    for level in map(str, LEVELS):
        result[level] = {}
        for name in METHODS:
            values = [row["levels"][level][name] for row in rows]
            count = sum(value["count"] for value in values)
            result[level][name] = {"count": count, "joint_coverage": sum(v["all_inside"] for v in values)/count,
                                   "multiple_miss_rate": sum(v["multiple_misses"] for v in values)/count,
                                   "mean_width_bp": 1e4*sum(v["width_sum"] for v in values)/count}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group.")
    args = parser.parse_args()
    historical = [row for row in observations(historical_windows()) if row["month"] >= "2024-01"]
    report = {"scope": "simultaneous empirical coverage of three virtual instruments; no portfolio decisions",
              "historical": summarize(historical), "artificial": {}, "runs": {}}
    start = 1346501 if args.fresh else 1344501
    cases = {"stable": partial(movement, scales=SCALES["stable"]), "heterogeneous": partial(heterogeneous, switching=True),
             "clustered_extremes": clustered_extremes}
    for index, (name, generator) in enumerate(cases.items()):
        runs = []
        for seed in range(start+index*100, start+index*100+12):
            data = study_data(fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12,
                                                 generate_moves=generator, warmup_days=45))
            runs.append({"seed": seed, "months": observations([(data, None, *month) for month in periods(data[0], YEAR)])})
        report["runs"][name] = runs
        report["artificial"][name] = summarize([row for run in runs for row in run["months"]])
        print("Completed", name, flush=True)
    path = Path(".local/virtual-joint-uncertainty-fresh.json" if args.fresh else ".local/virtual-joint-uncertainty.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
