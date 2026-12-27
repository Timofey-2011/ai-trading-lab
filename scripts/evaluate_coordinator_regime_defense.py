"""Compare causal regime defenses for the primary coordinator."""

import json
from functools import partial
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import lag
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries, stopped_signals, summary
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_filtered_trend_forecast import WINDOWS
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_primary_synthetic_years import SCENARIOS, SEEDS, moves
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-regime-defense.json")
VALIDATION_SEEDS = tuple(range(827401, 827406))
BASE = "current"


def features(data):
    market, closes = data[:2]
    log_price = np.log(closes)
    distance = np.cumsum(np.abs(log_price-lag(log_price, 1)), axis=0)
    efficiency = abs(log_price-lag(log_price, 96))/np.maximum(distance-lag(distance, 96), 1e-10)
    daily_vol = np.maximum(lag(market.daily_vol, 6), 1e-10)
    impulse = (log_price-lag(log_price, 6))/(daily_vol/2)
    sign = np.sign(log_price-lag(log_price, 24))
    flip_count = np.cumsum(sign != lag(sign, 1), axis=0)
    return efficiency, impulse, flip_count-lag(flip_count, 96)


def rules(data, market_features, trend, breakout, start, stop):
    market = data[0]
    indices = slice(start-1, stop-1)
    efficiency, impulse, flips = (feature[indices] for feature in market_features)
    trend_dir = trend[indices]
    breakout_dir = breakout[indices]
    direction = market.trends[48][indices]
    weekly = market.trends[168][indices]
    btc_impulse = impulse[:, :1]
    short_rebound = (breakout_dir >= 0) | ((btc_impulse < 1.1) & (impulse < 1.5))
    breakout_eff = (efficiency >= .10) | (efficiency[:, :1] >= .12)
    clean = (flips <= 7) | (abs(weekly) >= 1.5)
    trend_agrees = trend_dir*weekly > 0
    cross = (np.sign(direction) != np.sign(weekly)) & (abs(weekly) < 1.)
    btc_agrees = (breakout_dir*direction[:, :1] > 0) | (breakout_dir*weekly[:, :1] > 0)
    broad_long = (direction > 0).sum(axis=1, keepdims=True) >= 2
    broad_short = (direction < 0).sum(axis=1, keepdims=True) >= 2
    breadth = np.where(breakout_dir > 0, broad_long, broad_short)
    return {
        BASE: (None, None),
        "short_rebound": (None, short_rebound),
        "breakout_efficiency": (None, breakout_eff),
        "both_efficiency": (breakout_eff, breakout_eff),
        "both_efficiency_strict": (efficiency >= .13, efficiency >= .13),
        "btc_alignment": (None, btc_agrees),
        "range_alignment": (None, (~cross | breakout_eff) & btc_agrees),
        "trend_alignment": (trend_agrees, None),
        "breadth_rebound": (None, breadth & short_rebound),
        "efficiency_rebound": (breakout_eff, breakout_eff & short_rebound),
        "breakout_rebound": (None, breakout_eff & short_rebound),
        "avoid_whipsaws": (clean, clean),
        "avoid_breakout_whipsaws": (None, clean),
    }


def evaluate(windows, allocations, frozen, *, historical=False, exit_candidates=None, capture_break_failures=False,
             breadth_pairs=None, band_transform=None):
    rows = {}
    previous_market = None
    for (data, _, month, first, last), allocation in zip(windows, allocations, strict=True):
        if month != allocation["month"]:
            raise ValueError(f"Allocation mismatch in {month}")
        market = data[0]
        if market is not previous_market:
            bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data, breadth_pairs=breadth_pairs)
            if band_transform is not None:
                bands = band_transform(data, bands)
            btc_gate = weekly_reversal_gate(market)
            if exit_candidates is None:
                market_features = features(data)
            previous_market = market
        failures = {} if capture_break_failures else None
        trend, breakout = signals(data, frozen, bands, gates, first, last, allocation, break_failures=failures)
        trend = keep_confirmed_entries(trend, btc_gate[first-1:last-1], first, last)
        plan_cache = {}

        def replay(leg, allowed):
            cache_key = (id(leg), None if allowed is None else allowed.tobytes())
            if cache_key not in plan_cache:
                targets = leg if allowed is None else keep_confirmed_entries(leg, allowed, first, last)
                plan_cache[cache_key] = settle(market, targets, first, last)
            return plan_cache[cache_key]

        if exit_candidates is None:
            candidates = regime_replays(data, market_features, trend, breakout, first, last, replay)
        elif capture_break_failures:
            candidates = exit_candidates(data, trend, breakout, first, last, failures=failures)
        else:
            candidates = exit_candidates(data, trend, breakout, first, last)
        for key, (trend_result, breakout_result, *reserve) in candidates.items():
            weight, invested = allocation["trend_weight"], allocation["invested_share"]
            equity = (1-invested) + invested*(weight*np.array(trend_result["equity_cents"])
                                              + (1-weight)*np.array(breakout_result["equity_cents"]))/BUDGET
            trades = trend_result["trades"]+breakout_result["trades"]
            if reserve:
                reserve_result, = reserve
                equity += (1-invested)*(np.array(reserve_result["equity_cents"])/BUDGET-1)
                trades += reserve_result["trades"]
            result = float(100*(equity[-1]-1))
            if historical and key == BASE and not isclose(result, allocation["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Published baseline does not reconcile in {month}")
            rows.setdefault(key, []).append({"month": month, "return_pct": result,
                                             "hourly_factors": equity.tolist(),
                                             "trades": trades})
    return rows


def regime_replays(data, market_features, trend, breakout, first, last, replay):
    candidates = {key: (replay(trend, trend_gate), replay(breakout, breakout_gate))
                  for key, (trend_gate, breakout_gate) in
                  rules(data, market_features, trend, breakout, first, last).items()}
    market = data[0]
    base_trend, base_breakout = candidates[BASE]
    for mode in ("fixed_2pct", "fixed_3pct", "volatility"):
        stopped_trend = settle(market, stopped_signals(trend, data, first, last, mode), first, last)
        stopped_breakout = settle(market, stopped_signals(breakout, data, first, last, mode), first, last)
        candidates[f"both_stop_{mode}"] = (stopped_trend, stopped_breakout)
        candidates[f"trend_stop_{mode}"] = (stopped_trend, base_breakout)
        candidates[f"breakout_stop_{mode}"] = (base_trend, stopped_breakout)
    return candidates


def simulated(frozen, seeds, *, evaluator=evaluate, summarize_rows=None):
    if summarize_rows is None:
        summarize_rows = partial(summary, factor_field="hourly_factors")
    outcomes = []
    for index, (name, (quarters, noise, relative)) in enumerate(SCENARIOS.items()):
        regimes = [(name, drift/730, noise, .00006*np.sign(drift)) for drift in quarters for _ in range(3)]
        for seed in seeds:
            seed_for_scenario = seed + 100*index
            generator = partial(moves, scenario=name, relative=relative)
            contracts = fictional_contracts(seed=seed_for_scenario, regimes=regimes,
                                           generate_moves=generator, warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            rows = evaluator(windows, window_allocations(windows, frozen), frozen)
            outcomes.append({"scenario": name, "seed": seed_for_scenario,
                             "scores": {key: summarize_rows(months)
                                        for key, months in rows.items()}})
        print("Completed", name, "for", seeds[0], flush=True)
    return outcomes


def aggregate(outcomes):
    groups = {"all": outcomes, **{name: [row for row in outcomes if row["scenario"] == name] for name in SCENARIOS}}
    return {group: {key: {
        "median_pct": median(row["scores"][key]["compounded_pct"] for row in rows),
        "negative_years": sum(row["scores"][key]["compounded_pct"] < 0 for row in rows),
        "worst_hourly_drawdown_pct": max(row["scores"][key]["hourly_drawdown_pct"] for row in rows),
    } for key in rows[0]["scores"]} for group, rows in groups.items()}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    rows = evaluate(historical_windows(), published[ACTIVE_MODE]["monthly"], frozen, historical=True)
    historical = {key: {period: summary([row for row in months if first <= row["month"] <= last],
                                        factor_field="hourly_factors")
                        for period, (first, last) in WINDOWS.items()} for key, months in rows.items()}
    for key, values in historical.items():
        print("History", key, [(window, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2))
                               for window, result in values.items()], flush=True)
    stress = simulated(frozen, SEEDS)
    fresh = simulated(frozen, VALIDATION_SEEDS)
    save_report({"strategy": ACTIVE_MODE, "historical": historical,
                 "original_stress": aggregate(stress), "new_stress": aggregate(fresh),
                 "synthetic_runs": stress, "new_synthetic_runs": fresh}, REPORT)


if __name__ == "__main__":
    main()
