"""Causal hourly signals and continuous virtual-portfolio replay."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .market_day import market_votes, step_day


HOUR = 3600
WARMUP = 28 * 24 + 24
BLOCK = 7 * 24
CHECK_INTERVAL = 4
ALLOCATION = 20


@dataclass(frozen=True)
class TrendRule:
    signal: str
    lookback: int
    horizon: int


def signal_grid(candles, count, lookback):
    """Track volatility-adjusted trend and pullback recovery on closed hourly bars."""
    signals = {"trend": {}, "pullback": {}}
    for pair, bars in candles.items():
        closes = np.log([row["close"] for row in bars])
        btc_closes = np.log([row["close"] for row in candles["BTCUSDT"]])
        previous_break = False
        for cursor in range(0, count - 1, CHECK_INTERVAL):
            index = WARMUP + cursor
            recent = closes[index - lookback:index + 1]
            vol = float(np.diff(recent).std())
            score = float(recent[-1] - recent[0]) / (vol * sqrt(lookback)) if vol else 0
            market_up = btc_closes[index] > btc_closes[index - lookback]
            trend = market_up and score >= 1
            breakout = trend and recent[-1] > max(recent[-25:-1])
            if breakout and not previous_break:
                signals["trend"][cursor, pair] = score
            previous_break = breakout
            last_high = max(recent[-13:-1])
            pullback = last_high - min(recent[-5:-1])
            recovery = (vol > 0 and .75 * vol <= pullback <= 4 * vol and recent[-1] > max(recent[-4:-1])
                        and recent[-1] < last_high)
            if trend and recovery:
                signals["pullback"][cursor, pair] = score
    return signals


def ensemble_signals(candles, count):
    return {(cursor, pair): vote["up"] - vote["down"]
            for cursor in range(0, count - 1, CHECK_INTERVAL)
            for pair, bars in candles.items()
            if (vote := market_votes(bars[WARMUP + cursor - 95:WARMUP + cursor + 1], "1h"))["vote"] == "up"}


def full_hold(schedule, count, horizon):
    return {point: score for point, score in schedule.items() if point[0] + 1 + horizon < count}


def matched_schedule(selected, count, horizon, rng):
    """Sample the same number of proposals within each pair and seven-day block."""
    counts = {}
    for cursor, pair in selected:
        key = cursor // BLOCK, pair
        counts[key] = counts.get(key, 0) + 1
    schedule = {}
    for (week, pair), quantity in sorted(counts.items()):
        candidates = range(week * BLOCK, min((week + 1) * BLOCK, count - 1 - horizon), CHECK_INTERVAL)
        for cursor in rng.choice(candidates, size=quantity, replace=False):
            schedule[int(cursor), pair] = 0.0
    return schedule


def continuous_portfolio(candles, schedule, horizon, costs, budget):
    """Keep positions across days. Every order executes on the next hourly open."""
    count = len(next(iter(candles.values()))) - WARMUP
    setup = {"count": count, "warmup": WARMUP, "interval": "1h", "horizon": horizon,
             "budget": budget, "entry_allocation_pct": ALLOCATION, **vars(costs)}
    state = {"cash": budget, "positions": {}, "orders": [], "fees": 0, "peak_equity": budget,
             "max_drawdown_pct": 0.0}
    entered = {"up": 3, "down": 0, "strength": 0, "vote": "up", "specialists": []}
    skipped = {"up": 0, "down": 0, "strength": 0, "vote": "skip", "specialists": []}
    marks, previous = [], budget
    for cursor in range(count):
        votes = {pair: {**entered, "entry_score_bps": schedule[cursor, pair]}
                 if (cursor, pair) in schedule else skipped for pair in candles}
        state, _ = step_day({"setup": setup, "candles": candles, "cursor": cursor, "state": state},
                            observed_votes=votes)
        if (cursor + 1) % BLOCK == 0 or cursor == count - 1:
            marks.append(state["equity"] - previous)
            previous = state["equity"]
    assert not state["positions"] and not state["orders"]
    closed = [item["result"] for item in state["fills"] if item["side"] == "sell"]
    wins = [value for value in closed if value > 0]
    losses = [value for value in closed if value < 0]
    net, fees, friction = state["equity"] - budget, state["fees"], state.get("friction", 0)
    return {"signals": len(schedule), "trades": len(closed), "wins": len(wins),
            "net_cents": net, "fees_cents": fees, "friction_cents": friction, "gross_cents": net + fees + friction,
            "mean_win_cents": float(np.mean(wins)) if wins else None,
            "mean_loss_cents": float(np.mean(losses)) if losses else None,
            "drawdown_pct": state["max_drawdown_pct"], "turnover_cents":
            sum(fill["amount"] for fill in state["fills"] if fill["side"] == "buy"), "weekly_net_cents": marks}
