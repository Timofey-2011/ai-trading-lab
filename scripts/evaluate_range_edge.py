"""Diagnose standalone range trades and test stricter price and risk filters."""

import json
from functools import partial
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import lag, replay_month, rolling_mean
from scripts.evaluate_coordinator_confirmed_range import range_targets
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, simulated
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/range-edge.json")
BASE = "confirmed_range"
SETTINGS = {f"{hours}h_{move}z_{hold}h": (hours, move/10, hold)
            for hours, move, hold in product((48, 96), (15, 20, 25), (12, 30))}
TRAIN_SEEDS = tuple(range(1002201, 1002205))
TEST_SEEDS = tuple(range(1003101, 1003107))


def range_edge_targets(closes, first, last, settings):
    hours, threshold, max_hold = settings
    log_price = np.log(closes)
    center = lag(rolling_mean(log_price, hours), 1)
    second_moment = lag(rolling_mean(log_price**2, hours), 1)
    sigma = np.sqrt(np.maximum(second_moment-center**2, 1e-10))
    z = (log_price-center)/sigma
    center_drift = abs(center-lag(center, hours//2))/sigma
    recent_move = log_price-lag(log_price, 3)
    accumulated_path = np.cumsum(abs(log_price-lag(log_price, 1)), axis=0)
    efficiency = abs(log_price-lag(log_price, hours))/np.maximum(
        accumulated_path-lag(accumulated_path, hours), 1e-10)
    range_ok = (center_drift < .75) & (efficiency < .22)
    turn = (abs(lag(z, 3)) >= threshold) & (abs(z) >= .9) & (abs(z) < abs(lag(z, 3)))
    direction = -np.sign(z)
    eligible = range_ok & turn & (direction*recent_move > 0) & (abs(log_price-center) >= .01)
    targets = np.zeros(closes.shape, dtype=np.int8)
    for pair in range(closes.shape[1]):
        available = max(first-1, 2*hours)
        for at in np.flatnonzero(eligible[first-1:last-1, pair])+first-1:
            if at < available:
                continue
            sign = direction[at, pair]
            deadline = min(at+max_hold, last-1)
            movement = sign*(log_price[at+1:deadline, pair]-log_price[at, pair])
            goal = abs(log_price[at, pair]-center[at, pair])
            exits = np.flatnonzero((movement >= goal) | (movement <= -max(.007, .6*goal)))
            stop = at+1+int(exits[0]) if exits.size else deadline
            targets[at:stop, pair] = sign
            available = stop+8
    return targets


def evaluate_ranges(windows, _allocations=None, _frozen=None, *, selected=SETTINGS):
    output = {rule: [] for rule in (BASE, *selected)}
    for data, _, month, first, last in windows:
        market, closes = data[:2]
        empty = np.zeros(closes.shape, dtype=np.int8)
        baseline = range_targets(closes, empty, empty, first, last, (72, 3, False))
        plans = {BASE: baseline, **{key: range_edge_targets(closes, first, last, SETTINGS[key]) for key in selected}}
        for key, target in plans.items():
            result = replay_month(market, target, first, last, 1, STRESS, BUDGET, details=True,
                                  include_equity=True, fill_details=True, forced_close=True,
                                  margin_share=.50, vol_target=.025)
            output[key].append({"month": month, "return_pct": result["return_pct"], "trades": result["trades"],
                                "hourly_factors": [point/BUDGET for point in result["equity_cents"]],
                                "price_cents": sum(t["price_pnl_cents"] for t in result["trade_log"]),
                                "funding_cents": result["funding_cents"],
                                "execution_cents": result["fees_cents"]+result["friction_cents"]})
    return output


def metrics(rows):
    return {**summary(rows, factor_field="hourly_factors"),
            **{name: sum(row[name] for row in rows) for name in ("price_cents", "funding_cents", "execution_cents")}}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    training = simulated(frozen, TRAIN_SEEDS, evaluator=evaluate_ranges, summarize_rows=metrics)
    training_scores = aggregate(training)
    scores = training_scores["choppy_range"]
    finalists = sorted(SETTINGS, key=lambda rule: scores[rule]["median_pct"], reverse=True)[:3]
    fresh = simulated(frozen, TEST_SEEDS, evaluator=partial(evaluate_ranges, selected=finalists), summarize_rows=metrics)
    fresh_scores = aggregate(fresh)
    historical_rows = evaluate_ranges(historical_windows(), selected=finalists)
    history = {rule: {label: metrics([r for r in rows if (r["month"] >= "2025-01") == later])
                      for label, later in (("through_2024", False), ("from_2025", True))}
               for rule, rows in historical_rows.items()}
    for rule in (BASE, *finalists):
        choppy = [row["scores"][rule] for row in fresh if row["scenario"] == "choppy_range"]
        print(rule, fresh_scores["choppy_range"][rule],
              {key: round(median(row[key] for row in choppy), 2)
               for key in ("price_cents", "funding_cents", "execution_cents", "trades")}, flush=True)
    save_report({"source": "synthetic and historical virtual replay", "settings": SETTINGS,
                 "train_seeds": TRAIN_SEEDS, "test_seeds": TEST_SEEDS, "finalists": finalists,
                 "training": training_scores, "fresh": fresh_scores, "fresh_runs": fresh,
                 "historical": history}, REPORT)


if __name__ == "__main__":
    main()
