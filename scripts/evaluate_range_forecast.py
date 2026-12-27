"""Fit a causal rolling forecast of multi-hour returns inside ranges."""

import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab.intraday_evolution import lag, replay_month
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, simulated
from scripts.evaluate_range_edge import metrics
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/range-forecast.json")
SETTINGS = {f"{hours}h_{bps}bp": (hours, bps/10_000) for hours, bps in product((12, 24, 48), (40, 65))}
TRAIN_SEEDS = tuple(range(1002201, 1002205))
TEST_SEEDS = tuple(range(1003101, 1003107))


def predictors(data):
    market, closes = data[:2]
    log_price = np.log(closes)
    vol = np.maximum(market.daily_vol, .004)
    moves = [log_price-lag(log_price, n) for n in (3, 12, 24, 48, 96)]
    features = np.stack([*(move/vol for move in moves),
                         *(np.broadcast_to(move[:, :1]/vol[:, :1], vol.shape) for move in moves[1:]),
                         market.pressure], axis=-1)
    distance = np.cumsum(abs(log_price-lag(log_price, 1)), axis=0)
    efficiency = abs(log_price-lag(log_price, 168))/np.maximum(distance-lag(distance, 168), 1e-10)
    return log_price, features, (efficiency < .20) & (efficiency[:, :1] < .20)


def forecast(indices, features, prices, first, horizon):
    prior = np.arange(max(168, first-24*90), first-horizon, 6)
    if len(prior) < 70:
        return np.zeros(features[indices].shape[:2])
    target = np.clip(prices[prior+horizon]-prices[prior], -.15, .15)
    columns = features.shape[-1]
    model = make_pipeline(StandardScaler(), Ridge(alpha=100))
    model.fit(features[prior].reshape(-1, columns), target.reshape(-1))
    return model.predict(features[indices].reshape(-1, columns)).reshape(features[indices].shape[:2])


def forecast_targets(prices, range_ok, indices, expected, first, last, horizon, minimum):
    targets = np.zeros(prices.shape, dtype=np.int8)
    available = np.full(prices.shape[1], first-1, dtype=int)
    for at, prediction in zip(indices, expected, strict=True):
        active = (abs(prediction) >= minimum) & range_ok[at] & (available <= at)
        end = min(at+horizon, last-1)
        targets[at:end, active] = np.sign(prediction[active])
        available[active] = end+6
    return targets


def evaluate_ranges(windows, _allocations=None, _frozen=None, *, selected=SETTINGS, regime_gate=None):
    output = {key: [] for key in selected}
    previous_market = None
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            if regime_gate is not None:
                range_ok &= regime_gate(prices, market)
            previous_market = market
        indices = np.arange(first-1, last-1, 6)
        forecasts = {hours: forecast(indices, features, prices, first, hours)
                     for hours in {SETTINGS[key][0] for key in selected}}
        for key in selected:
            horizon, minimum = SETTINGS[key]
            expected = forecasts[horizon]
            targets = forecast_targets(prices, range_ok, indices, expected, first, last, horizon, minimum)
            result = replay_month(market, targets, first, last, 1, STRESS, BUDGET, details=True,
                                  include_equity=True, fill_details=True, forced_close=True,
                                  margin_share=.50, vol_target=.025)
            output[key].append({"month": month, "return_pct": result["return_pct"], "trades": result["trades"],
                                "hourly_factors": [point/BUDGET for point in result["equity_cents"]],
                                "price_cents": sum(t["price_pnl_cents"] for t in result["trade_log"]),
                                "funding_cents": result["funding_cents"],
                                "execution_cents": result["fees_cents"]+result["friction_cents"]})
    return output


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    training = simulated(frozen, TRAIN_SEEDS, evaluator=evaluate_ranges, summarize_rows=metrics)
    early = aggregate(training)
    chosen = sorted(SETTINGS, key=lambda rule: early["choppy_range"][rule]["median_pct"], reverse=True)[:2]
    fresh = simulated(frozen, TEST_SEEDS, evaluator=partial(evaluate_ranges, selected=chosen), summarize_rows=metrics)
    rows = evaluate_ranges(historical_windows(), selected=chosen)
    history = {rule: {label: metrics([r for r in series if (r["month"] >= "2025-01") == later])
                      for label, later in (("through_2024", False), ("from_2025", True))}
               for rule, series in rows.items()}
    save_report({"strategy": "rolling range forecast", "rules": SETTINGS, "chosen": chosen, "training": early,
                 "fresh": aggregate(fresh), "fresh_runs": fresh, "history": history}, REPORT)


if __name__ == "__main__":
    main()
