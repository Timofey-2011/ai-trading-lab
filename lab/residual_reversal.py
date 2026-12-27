"""Short-lived spot dislocations relative to the other two coins in the study."""

from dataclasses import dataclass
from math import sqrt

import numpy as np


FIT_DAYS = 60
SIZING_DAYS = 20
DAILY_VOL_TARGET = 0.025


@dataclass(frozen=True)
class Reversal:
    shock_days: int
    entry_z: float
    max_days: int


def observations(candles, shock_days):
    """Index i describes a decision available at open i, before using that day's prices."""
    pairs = sorted(candles)
    if len(pairs) != 3:
        raise ValueError("The reference basket needs two peers for each coin")
    levels = np.log([[bar["close"] for bar in candles[pair]] for pair in pairs])
    returns = np.diff(levels, axis=1)
    by_day = [{} for _ in levels[0]]
    for column, pair in enumerate(pairs):
        coin = returns[column]
        peers = np.delete(returns, column, axis=0).mean(axis=0)
        for i in range(FIT_DAYS + shock_days + 1, len(by_day)):
            end = i - 1
            split = end - shock_days
            x, y = peers[split-FIT_DAYS:split], coin[split-FIT_DAYS:split]
            centered = x - x.mean()
            variance = centered @ centered
            if variance <= 1e-14:
                continue
            beta = centered @ (y - y.mean()) / variance
            alpha = y.mean() - beta * x.mean()
            residual_sd = np.linalg.norm(y - alpha - beta * x) / sqrt(FIT_DAYS - 2)
            move = coin[split:end].sum()
            gap = move - alpha * shock_days - beta * peers[split:end].sum()
            if residual_sd <= 1e-8 or gap >= 0 or move >= 0:
                continue
            vol = coin[end-SIZING_DAYS:end].std(ddof=1)
            by_day[i][pair] = {"z": float(-gap / (residual_sd * sqrt(shock_days))),
                               "gap": float(gap), "beta": float(beta), "alpha": float(alpha),
                               "fraction": min(1.0, DAILY_VOL_TARGET / float(vol)) if vol > 0 else 1.0}
    return by_day


def schedule(candles, signals, start, stop, rule):
    """Freeze the relative-price model and position size at entry."""
    if start < FIT_DAYS + rule.shock_days + 1 or stop - start < 2:
        raise ValueError("Insufficient warm-up or replay length")
    held = None
    targets, fractions, events = [], [], []
    for i in range(start, stop):
        if held is not None:
            peer_moves = [np.log(bars[i-1]["close"] / bars[entry-1]["close"])
                          for pair, bars in candles.items() if pair != held]
            move = np.log(candles[held][i-1]["close"] / candles[held][entry-1]["close"])
            recovery = move - signal["beta"] * np.mean(peer_moves) - signal["alpha"] * (i - entry)
            if recovery >= -signal["gap"] / 2 or i - entry >= rule.max_days or i == stop - 1:
                events[-1]["exit_reason"] = ("half_recovery" if recovery >= -signal["gap"] / 2 else
                                             "timer" if i - entry >= rule.max_days else "period_end")
                held = None
        elif i < stop - 1 and signals[i]:
            pair = max(sorted(signals[i]), key=lambda p: signals[i][p]["z"])
            signal = signals[i][pair]
            if signal["z"] >= rule.entry_z:
                held, entry = pair, i
                events.append({"pair": held, "signal_close_utc": candles[held][i-1]["close_time"], **signal})
        targets.append(held)
        fractions.append(signal["fraction"] if held is not None else 0.0)
    return targets, fractions, events
