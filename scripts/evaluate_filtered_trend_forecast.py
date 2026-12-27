"""Compare trend-entry forecasts on completed trades and chronologically later entries."""

import json
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab.intraday_evolution import lag
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries, summary
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_defensive_fictional_years import SEEDS, scenario_years
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_walk_forward import save_report
from scripts.evaluate_synthetic_year import YEAR
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import PREVIOUS_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/filtered-trend-forecast.json")
VARIANTS = ("main", "three_horizons", "no_recent_btc_reversal", "btc_reversal_mild", "local_and_btc_reversal",
            "btc_reversal_when_week_is_weak", "btc_reversal_when_day_is_weak", "strong_trend_exception",
            "breadth_48h", "holdout_logistic_25", "holdout_logistic_40", "holdout_logistic_50",
            "holdout_ridge", "holdout_ridge_mild", "holdout_ridge_extreme")
WINDOWS = {"full": ("2020-10", "2026-11"), "2023_24": ("2023-01", "2024-12"),
           "later": ("2025-01", "2026-11"), "2026": ("2026-01", "2026-11")}
LEARNING_FROM = "2023-01"
BEST_RULE = "btc_reversal_when_week_is_weak"
FRESH_SEEDS = tuple(range(935041, 935049))


def synthetic_check(frozen, seeds=SEEDS, *, market_years=None):
    outcomes = []
    years = scenario_years(seeds) if market_years is None else market_years
    for scenario, seed, contracts in years:
        data = study_data(contracts)
        market = data[0]
        windows = [(data, None, *month) for month in periods(market, YEAR)]
        allocations = window_allocations(windows, frozen)
        bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data)
        allowed = weekly_reversal_gate(market)
        rows = {"main": [], BEST_RULE: []}
        for (_, _, month, first, last), allocation in zip(windows, allocations, strict=True):
            trend, breakout = signals(data, frozen, bands, gates, first, last, allocation)
            filtered = keep_confirmed_entries(trend, allowed[first-1:last-1, 0], first, last)
            breakout_result = settle(market, breakout, first, last)
            breakout_value = np.array(breakout_result["equity_cents"])
            weight, invested = allocation["trend_weight"], allocation["invested_share"]
            for key, plan in (("main", trend), (BEST_RULE, filtered)):
                trend_result = settle(market, plan, first, last)
                trend_value = np.array(trend_result["equity_cents"])
                equity = (1-invested) + invested*(weight*trend_value+(1-weight)*breakout_value)/BUDGET
                rows[key].append({"month": month, "return_pct": float(100*(equity[-1]-1)),
                                  "hourly_factors": equity.tolist(),
                                  "trades": trend_result["trades"]+breakout_result["trades"]})
        outcomes.append({"scenario": scenario, "seed": seed,
                         "summary": {key: summary(legs, factor_field="hourly_factors") for key, legs in rows.items()}})
    pooled = {key: {"median_pct": median(row["summary"][key]["compounded_pct"] for row in outcomes),
                    "worst_hourly_drawdown_pct": max(row["summary"][key]["hourly_drawdown_pct"] for row in outcomes)}
              for key in ("main", BEST_RULE)}
    return {"runs": outcomes, "summary": pooled}


def forecast_features(data, indices, pairs):
    market, closes = data[:2]
    log_price = np.log(closes)
    fast_btc = log_price[:, 0]-lag(log_price[:, 0], 24)
    fast_asset = log_price-lag(log_price, 24)
    breadth = (market.trends[48][indices] > 0).mean(axis=1)
    return np.column_stack([
        *(market.trends[hours][indices, pairs] for hours in (6, 12, 24, 48, 96, 168)),
        *(market.trends[hours][indices, 0] for hours in (6, 24, 96, 168)),
        breadth, market.daily_vol[indices, pairs], market.daily_vol[indices, 0],
        fast_asset[indices, pairs]-fast_btc[indices],
    ])


def candidate_entries(trend, data, result, first, last):
    market = data[0]
    visible = trend[first-1:last-1]
    changed = np.vstack((np.ones_like(visible[:1], dtype=bool), visible[1:] != visible[:-1]))
    decision_offset, pairs = np.nonzero(changed & (visible > 0))
    examples = forecast_features(data, decision_offset+first-1, pairs)
    closed = {(trade["entry_utc"], trade["pair_index"]): trade for trade in result["trade_log"]}
    observations = []
    for offset, pair, features in zip(decision_offset, pairs, examples, strict=True):
        trade = closed.get((market.times[first+offset], pair))
        if trade is not None:
            notional = trade["quantity"]*trade["entry_reference"]
            if notional > 0:
                observations.append((trade["exit_utc"], features, 100*trade["net_cents"]/notional))
    return decision_offset, pairs, examples, observations


def train_and_predict(history, now, examples):
    complete = [row for row in history if row[0] < now]
    if len(complete) < 70 or not len(examples):
        return None, None, len(complete)
    features = np.array([row[1] for row in complete])
    returns = np.array([row[2] for row in complete])
    wins = returns > 0
    regularization = {"alpha": 4.} if "alpha" in LogisticRegression().get_params() else {"C": .25}
    classifier = make_pipeline(StandardScaler(), LogisticRegression(**regularization))
    regressor = make_pipeline(StandardScaler(), Ridge(alpha=30))
    return (classifier.fit(features, wins).predict_proba(examples)[:, 1],
            regressor.fit(features, returns).predict(examples), len(complete))


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[PREVIOUS_MODE]["monthly"]
    history, previous_market = [], None
    monthly = {key: [] for key in VARIANTS}
    for (data, _, month, first, last), allocation in zip(historical_windows(), allocations, strict=True):
        if month != allocation["month"]:
            raise ValueError(f"Unmatched month {month}")
        market = data[0]
        if market is not previous_market:
            bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data)
            previous_market = market
        trend, breakout = signals(data, frozen, bands, gates, first, last, allocation)
        base_trend = settle(market, trend, first, last, fill_details=True)
        base_breakout = settle(market, breakout, first, last)
        offsets, pairs, features, observations = candidate_entries(trend, data, base_trend, first, last)
        probability, expected, trained = (train_and_predict(history, market.times[first], features)
                                          if month >= LEARNING_FROM else (None, None, len(history)))
        history.extend(observations)
        at = first-1+offsets
        gates_at_entry = {
            "three_horizons": (market.trends[24][at, pairs] > 0) & (market.trends[96][at, pairs] > 0),
            "no_recent_btc_reversal": market.trends[12][at, 0] >= -.25,
            "btc_reversal_mild": market.trends[12][at, 0] >= -.55,
            "local_and_btc_reversal": (market.trends[12][at, 0] >= -.25) | (market.trends[12][at, pairs] >= -.25),
            BEST_RULE: weekly_reversal_gate(market)[at, 0],
            "btc_reversal_when_day_is_weak": (market.trends[12][at, 0] >= -.25) | (market.trends[24][at, 0] > 0),
            "strong_trend_exception": (market.trends[12][at, 0] >= -.25) | (market.trends[96][at, pairs] > .75),
            "breadth_48h": (market.trends[48][at] > 0).sum(axis=1) >= 2,
        }
        if probability is not None:
            gates_at_entry.update(holdout_logistic_25=probability >= .25, holdout_logistic_40=probability >= .40,
                                  holdout_logistic_50=probability >= .50, holdout_ridge=expected >= 0,
                                  holdout_ridge_mild=expected >= -.40, holdout_ridge_extreme=expected >= -1.5)
        weight, invested = allocation["trend_weight"], allocation["invested_share"]
        for key in VARIANTS:
            forecast = gates_at_entry.get(key)
            outcome = base_trend
            if forecast is not None:
                allowed = np.ones_like(trend[first-1:last-1], dtype=bool)
                allowed[offsets, pairs] = forecast
                filtered = keep_confirmed_entries(trend, allowed, first, last)
                outcome = settle(market, filtered, first, last, fill_details=True)
            equity = (1-invested) + invested*(weight*np.array(outcome["equity_cents"])
                                              + (1-weight)*np.array(base_breakout["equity_cents"]))/BUDGET
            result = float(100*(equity[-1]-1))
            if key == "main" and not isclose(result, allocation["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Control differs in {month}")
            monthly[key].append({"month": month, "return_pct": result,
                                 "hourly_factors": equity.tolist(), "trades": outcome["trades"]+base_breakout["trades"],
                                 "trend_trades": outcome["trades"], "train_trades": trained,
                                 "wrong_way": sum(t["price_pnl_cents"] < 0 for t in outcome["trade_log"])})
    result = {}
    for key, rows in monthly.items():
        result[key] = {}
        for period, (first, last) in WINDOWS.items():
            subset = [row for row in rows if first <= row["month"] <= last]
            result[key][period] = {**summary(subset, factor_field="hourly_factors"),
                                   "trend_trades": sum(row["trend_trades"] for row in subset),
                                   "wrong_way": sum(row["wrong_way"] for row in subset)}
        print(key, [(window, round(value["annualized_pct"], 2), round(value["hourly_drawdown_pct"], 2),
                     value["negative"], value["wrong_way"], value["trend_trades"])
                    for window, value in result[key].items()], flush=True)
    compact = {key: [{field: value for field, value in row.items() if field != "hourly_factors"} for row in rows]
               for key, rows in monthly.items()}
    synthetic = synthetic_check(frozen)
    print("Synthetic:", synthetic["summary"], flush=True)
    fresh = synthetic_check(frozen, FRESH_SEEDS)
    print("Fresh synthetic:", fresh["summary"], flush=True)
    save_report({"windows": WINDOWS, "scores": result, "monthly": compact, "synthetic": synthetic,
                 "fresh_synthetic": fresh}, REPORT)


if __name__ == "__main__":
    main()
