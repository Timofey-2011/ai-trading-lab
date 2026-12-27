"""Extend profitable coordinator positions after an ordinary exit signal."""

from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.filtered_coordinator_signals import settle


REPORT = Path(".local/coordinator-winner-extension.json")
SEEDS = tuple(range(906201, 906206))
SETTINGS = {
    f"{leg}_profit{profit}_trail{trail}_hold{hours}": (leg, profit/10, trail/10, hours)
    for leg, profit, trail, hours in product(("trend", "breakout", "both"), (10, 20), (7, 14), (24, 72))
}


def extend_winners(plan, market, closes, first, last, settings):
    """Keep the original position only while its gain and directional trend persist."""
    _, profit, trail, hours = settings
    result = plan.copy()
    start, stop = first-1, last-1
    for pair, series in enumerate(plan[start:stop].T):
        boundaries = np.r_[0, np.flatnonzero(series[1:] != series[:-1])+1, len(series)]+start
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            direction = plan[left, pair]
            if direction == 0 or right == stop or plan[right, pair] != 0:
                continue
            entry = market.opens[left+1, pair]
            vol = max(.005, market.daily_vol[left, pair])
            gain = direction*(closes[right, pair]/entry-1)
            if gain < profit*vol or direction*market.trends[24][right, pair] <= 0:
                continue
            peak = np.max(direction*(closes[left+1:right+1, pair]/entry-1))
            for at in range(right, min(right+hours, stop)):
                gain = direction*(closes[at, pair]/entry-1)
                peak = max(peak, gain)
                if (plan[at, pair] != 0 or gain <= 0 or peak-gain >= trail*vol
                        or direction*market.trends[24][at, pair] <= 0):
                    break
                result[at, pair] = direction
    return result


def replays(data, trend, breakout, first, last, *, selected=None):
    market, closes = data[:2]
    cache = {}

    def replay(plan):
        pattern = plan[first-1:last-1].tobytes()
        if pattern not in cache:
            cache[pattern] = settle(market, plan, first, last)
        return cache[pattern]

    result = {BASE: (replay(trend), replay(breakout))}
    for key in SETTINGS if selected is None else selected:
        settings = SETTINGS[key]
        leg = settings[0]
        trend_plan = extend_winners(trend, market, closes, first, last, settings) if leg != "breakout" else trend
        breakout_plan = extend_winners(breakout, market, closes, first, last, settings) if leg != "trend" else breakout
        result[key] = (replay(trend_plan), replay(breakout_plan))
    return result


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT, fresh_seeds=SEEDS, compare_top_months=True)
