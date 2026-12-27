"""Replay waiting briefly for a better entry after a coordinator signal."""

from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.filtered_coordinator_signals import settle


REPORT = Path(".local/coordinator-pullback-entry.json")
SEEDS = tuple(range(917301, 917306))
SETTINGS = {
    f"{leg}_{hours}h_{bps}bp_{fallback}": (leg, hours, bps/10_000, fallback)
    for leg, hours, bps, fallback in product(("trend", "breakout", "both"), (3, 6), (15, 35), ("enter", "skip"))
}


def wait_for_pullback(plan, opens, closes, first, last, settings):
    """Observe a pullback on a closed candle and submit the order at the next open."""
    _, hours, improvement, fallback = settings
    result = plan.copy()
    start, stop = first-1, last-1
    for pair, series in enumerate(plan[start:stop].T):
        boundaries = np.r_[0, np.flatnonzero(series[1:] != series[:-1])+1, len(series)]+start
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            direction = plan[left, pair]
            if direction == 0:
                continue
            reference = opens[left+1, pair]
            deadline = min(left+hours, right-1)
            moves = direction*(closes[left+1:deadline+1, pair]/reference-1)
            reached = np.flatnonzero(moves <= -improvement)
            if reached.size:
                entry = left+1+int(reached[0])
            else:
                entry = left+hours if fallback == "enter" and left+hours < right else right
            result[left:entry, pair] = 0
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
        trend_plan = wait_for_pullback(trend, market.opens, closes, first, last, settings) if leg != "breakout" else trend
        breakout_plan = wait_for_pullback(breakout, market.opens, closes, first, last, settings) if leg != "trend" else breakout
        result[key] = (replay(trend_plan), replay(breakout_plan))
    return result


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT, fresh_seeds=SEEDS, compare_top_months=True)
