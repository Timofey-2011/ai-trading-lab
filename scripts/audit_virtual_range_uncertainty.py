"""Evaluate predictive interval coverage on archived and artificial virtual observations."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from lab.intraday_evolution import lag, rolling_mean

from scripts.audit_virtual_range_forecasts import normalized_forecast, stressed_moves
from scripts.audit_virtual_range_horizon_phases import phase_indices
from scripts.audit_virtual_range_reversion import REVERSION
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import PAIRS, YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


HORIZON = 12
LEVELS = (.8, .9)
METHODS = ("raw_quantiles", "scaled_quantiles", "calibrated_zero", "calibrated_model")
STRESS_METHODS = (*METHODS, "fast_calibration", "fast_volatility")
MIX_METHODS = (*STRESS_METHODS, "fixed_blend", "adaptive_blend")
ROBUST_METHODS = (*MIX_METHODS, "robust_fast", "robust_blend")
ASYMMETRIC_METHODS = (*ROBUST_METHODS, "asymmetric_fast", "asymmetric_blend")
ASSET_METHODS = (*ROBUST_METHODS, "asset_blend", "asset_shrink")
ONLINE_METHODS = (*ROBUST_METHODS, "online_short", "online_long")
GROUPS = ("all", "stable_range", "outside_range")


def conformal_radius(values, level):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    index = min(int(np.ceil((len(values)+1)*level))-1, len(values)-1)
    return float(np.partition(values, index)[index])


def interval_blend(slow, fast, slow_scale, fast_scale):
    weight = np.clip(abs(np.log(fast_scale/slow_scale))/np.log(2.), 0., 1.)
    return tuple((1-weight)*left+weight*right for left, right in zip(slow, fast, strict=True))


def robust_volatility(prices):
    return np.maximum(np.sqrt(24*np.pi/2)*rolling_mean(abs(prices-lag(prices, 1)), 24), .004)


def bounds(indices, prior, prices, features, volatility, completed, *, fast_scale=None, mix=False, robust_scale=None, asymmetric=False, per_asset=False, levels=LEVELS):
    scale = np.maximum(volatility, .004)
    actual_history = prices[prior+HORIZON]-prices[prior]
    normalized_history = actual_history/scale[prior]
    center = normalized_forecast(indices, prior, features, prices, volatility, horizon=HORIZON)
    recent = np.concatenate(completed[-3:], axis=0) if completed else np.empty((0, 2))
    estimates = {}
    for level in levels:
        tails = ((1-level)/2, (1+level)/2)
        raw = np.quantile(actual_history, tails, axis=0)
        scaled = np.quantile(normalized_history, tails, axis=0)
        fallback = conformal_radius(abs(normalized_history).reshape(-1), level)
        zero_radius = conformal_radius(recent[:, 0], level) if len(recent) >= 60 else fallback
        model_radius = conformal_radius(recent[:, 1], level) if len(recent) >= 60 else fallback
        estimates[str(level)] = {
            "raw_quantiles": (np.broadcast_to(raw[0], center.shape), np.broadcast_to(raw[1], center.shape)),
            "scaled_quantiles": (scaled[0]*scale[indices], scaled[1]*scale[indices]),
            "calibrated_zero": (-zero_radius*scale[indices], zero_radius*scale[indices]),
            "calibrated_model": (center-model_radius*scale[indices], center+model_radius*scale[indices]),
        }
        if fast_scale is not None:
            last = completed[-1] if completed else np.empty((0, 3))
            fast_radius = conformal_radius(last[:, 0], level) if len(last) >= 60 else fallback
            fallback_fast = conformal_radius(abs(actual_history/fast_scale[prior]).reshape(-1), level)
            fast_vol_radius = conformal_radius(recent[:, 2], level) if len(recent) >= 60 else fallback_fast
            estimates[str(level)].update(fast_calibration=(-fast_radius*scale[indices], fast_radius*scale[indices]),
                                         fast_volatility=(-fast_vol_radius*fast_scale[indices], fast_vol_radius*fast_scale[indices]))
            if mix:
                slow, fast = estimates[str(level)]["calibrated_zero"], estimates[str(level)]["fast_volatility"]
                estimates[str(level)].update(fixed_blend=tuple((a+b)/2 for a, b in zip(slow, fast, strict=True)),
                                             adaptive_blend=interval_blend(slow, fast, scale[indices], fast_scale[indices]))
            if robust_scale is not None:
                fallback_robust = conformal_radius(abs(actual_history/robust_scale[prior]).reshape(-1), level)
                robust_radius = conformal_radius(recent[:, 3], level) if len(recent) >= 60 else fallback_robust
                robust = (-robust_radius*robust_scale[indices], robust_radius*robust_scale[indices])
                estimates[str(level)].update(robust_fast=robust,
                                             robust_blend=interval_blend(estimates[str(level)]["calibrated_zero"], robust, scale[indices], robust_scale[indices]))
                if per_asset:
                    pairs = prices.shape[1]
                    samples = recent[:, 3].reshape(-1, pairs) if len(recent) >= 60*pairs else abs(actual_history/robust_scale[prior])
                    radii = np.array([conformal_radius(column, level) for column in samples.T])
                    for name, radius in (("asset_blend", radii), ("asset_shrink", (radii+robust_radius)/2)):
                        local = (-radius*robust_scale[indices], radius*robust_scale[indices])
                        estimates[str(level)][name] = interval_blend(estimates[str(level)]["calibrated_zero"], local, scale[indices], robust_scale[indices])
                if asymmetric:
                    slow_samples = recent[:, 4] if len(recent) >= 60 else normalized_history.reshape(-1)
                    robust_samples = recent[:, 5] if len(recent) >= 60 else (actual_history/robust_scale[prior]).reshape(-1)
                    slow_q, robust_q = np.quantile(slow_samples, tails), np.quantile(robust_samples, tails)
                    slow_bounds = tuple(q*scale[indices] for q in slow_q)
                    robust_bounds = tuple(q*robust_scale[indices] for q in robust_q)
                    estimates[str(level)].update(asymmetric_fast=robust_bounds,
                                                 asymmetric_blend=interval_blend(slow_bounds, robust_bounds, scale[indices], robust_scale[indices]))
    return estimates, center


def measure_interval(lower, upper, actual, mask, level):
    lower, upper, outcome = lower[mask], upper[mask], actual[mask]
    width = upper-lower
    penalty = (2/(1-level))*(np.maximum(lower-outcome, 0.)+np.maximum(outcome-upper, 0.))
    return {"count": len(outcome), "covered": int(np.count_nonzero((lower <= outcome) & (outcome <= upper))),
            "lower_misses": int(np.count_nonzero(outcome < lower)), "upper_misses": int(np.count_nonzero(outcome > upper)),
            "width_sum": float(width.sum()), "score_sum": float((width+penalty).sum())}


def online_radii(indices, prior, prices, scale, completed, *, horizon, level, limit):
    known = np.concatenate(completed[-3:], axis=0)[:, 3] if completed else abs((prices[prior+horizon]-prices[prior])/scale[prior]).reshape(-1)
    history = list(known[-limit:])
    radii = []
    cursor = 0
    for now in indices:
        # A previous observation is eligible only after its full outcome interval has ended.
        while cursor < len(indices) and indices[cursor]+horizon < now:
            at = indices[cursor]
            history.extend(abs((prices[at+horizon]-prices[at])/scale[at]))
            cursor += 1
        radii.append(conformal_radius(history[-limit:], level))
    return np.asarray(radii)[:, None]


def observations(windows, *, stress=False, mix=False, robust=False, asymmetric=False, per_asset=False, levels=LEVELS, sequence=False, online=False):
    robust = robust or asymmetric or per_asset or online
    previous_market = None
    completed = []
    rows = []
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            range_ok &= stable(prices, market, settings=(168, .35))
            fast_scale = np.maximum(np.sqrt(24*rolling_mean((prices-lag(prices, 1))**2, 24)), .004) if stress or mix or robust else None
            robust_scale = robust_volatility(prices) if robust else None
            previous_market = market
        indices, _ = phase_indices(first, last)
        prior = np.arange(max(168, first-24*90), first-HORIZON, HORIZON)
        if len(prior) < 70 or not len(indices):
            continue
        estimates, center = bounds(indices, prior, prices, features, market.daily_vol, completed, fast_scale=fast_scale, mix=mix or robust, robust_scale=robust_scale, asymmetric=asymmetric, per_asset=per_asset, levels=levels)
        actual = prices[indices+HORIZON]-prices[indices]
        eligible = range_ok[indices]
        masks = {"all": np.ones_like(eligible), "stable_range": eligible, "outside_range": ~eligible}
        if per_asset:
            masks.update({name: eligible & (np.arange(len(PAIRS)) == pair) for pair, name in enumerate(PAIRS)})
        row = {"month": month, "levels": {}}
        if sequence:
            row["miss_sequences"] = {}
        for level in levels:
            key = str(level)
            if online:
                for name, limit in (("online_short", 120), ("online_long", 360)):
                    radius = online_radii(indices, prior, prices, robust_scale, completed, horizon=HORIZON, level=level, limit=limit)
                    fast = (-radius*robust_scale[indices], radius*robust_scale[indices])
                    estimates[key][name] = interval_blend(estimates[key]["calibrated_zero"], fast,
                                                          np.maximum(market.daily_vol[indices], .004), robust_scale[indices])
            row["levels"][key] = {group: {name: measure_interval(*estimates[key][name], actual, mask, level) for name in (ONLINE_METHODS if online else ASSET_METHODS if per_asset else ASYMMETRIC_METHODS if asymmetric else ROBUST_METHODS if robust else MIX_METHODS if mix else STRESS_METHODS if stress else METHODS)}
                                  for group, mask in masks.items()}
            if sequence:
                row["miss_sequences"][key] = {name: ((actual < lower) | (actual > upper)).astype(int).tolist()
                                              for name, (lower, upper) in estimates[key].items()}
        scale = np.maximum(market.daily_vol[indices], .004)
        residuals = [abs(actual/scale).reshape(-1), abs((actual-center)/scale).reshape(-1)]
        if stress or mix or robust:
            residuals.append(abs(actual/fast_scale[indices]).reshape(-1))
        if robust:
            residuals.append(abs(actual/robust_scale[indices]).reshape(-1))
        if asymmetric:
            residuals.extend(((actual/scale).reshape(-1), (actual/robust_scale[indices]).reshape(-1)))
        completed.append(np.column_stack(residuals))
        rows.append(row)
    return rows


def summarize(rows, *, methods=METHODS, groups=GROUPS, levels=LEVELS):
    result = {}
    for level in map(str, levels):
        result[level] = {}
        for group in groups:
            result[level][group] = {}
            for name in methods:
                values = [row["levels"][level][group][name] for row in rows]
                count = sum(value["count"] for value in values)
                if count:
                    result[level][group][name] = {"count": count, "coverage": sum(v["covered"] for v in values)/count,
                                                 "lower_miss_rate": sum(v["lower_misses"] for v in values)/count,
                                                 "upper_miss_rate": sum(v["upper_misses"] for v in values)/count,
                                                 "mean_width_bp": 1e4*sum(v["width_sum"] for v in values)/count,
                                                 "interval_score_bp": 1e4*sum(v["score_sum"] for v in values)/count}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    args = parser.parse_args()
    historical = observations(historical_windows())
    report = {"scope": "virtual predictive intervals using only earlier completed labels; reported empirical coverage is not a theoretical guarantee",
              "historical": summarize([row for row in historical if row["month"] >= "2024-01"]),
              "historical_months": historical, "artificial": {}, "runs": {}}
    start = 1310501 if args.fresh else 1308501
    for label, limits in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=limits))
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
        report["artificial"][label] = {name: summarize(rows) for name, rows in families.items()}
        print("Completed", label, flush=True)
    path = Path(".local/virtual-range-uncertainty-fresh.json" if args.fresh else ".local/virtual-range-uncertainty.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
