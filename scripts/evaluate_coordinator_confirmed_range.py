"""Replay trades inside a range after repeated turns at both boundaries."""

from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag
from scripts.evaluate_channel_breakouts import channels
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS as SHORT_SETTINGS, exit_bands
from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE


REPORT = Path(".local/coordinator-confirmed-range.json")
SETTINGS = {f"{hours}h_{turns}turns_{'idle' if idle else 'all'}": (hours, turns, idle)
            for hours, turns, idle in product((72, 120, 168), (2, 3), (False, True))}


def range_targets(closes, trend, breakout, first, last, settings):
    hours, turns, idle = settings
    start, stop = first-1, last-1
    data_start = max(0, start-2*hours-2)
    prices = closes[data_start:stop]
    high, low = channels(prices, {hours})[hours]
    valid = np.isfinite(high) & np.isfinite(low)
    high = np.where(valid, high, prices)
    low = np.where(valid, low, prices)
    width = high-low
    level = np.divide(prices-low, width, out=np.full_like(prices, .5), where=width > 1e-10)
    previous = lag(level, 1)
    up = (previous <= .20) & (level > .20) & (level <= .35) & (prices > lag(prices, 1))
    down = (previous >= .80) & (level < .80) & (level >= .65) & (prices < lag(prices, 1))
    both = np.ones_like(up)
    for event in (up, down):
        counts = np.cumsum(event, axis=0)
        both &= counts-lag(counts, hours) >= turns
    midpoint = (high+low)/2
    targets = np.zeros_like(trend)
    offset = start-data_start
    for pair in range(prices.shape[1]):
        available = offset
        candidates = np.flatnonzero((both & (up | down))[offset:, pair])+offset
        for at in candidates:
            if at < available or at < 2*hours:
                continue
            absolute = data_start+at
            if idle and (trend[absolute, pair] or breakout[absolute, pair]):
                continue
            direction = 1 if up[at, pair] else -1
            price, goal = prices[at, pair], midpoint[at, pair]
            if direction*(goal-price)/price < .008:
                continue
            boundary = low[at, pair] if direction > 0 else high[at, pair]
            deadline = min(at+36, len(prices))
            seen = prices[at+1:deadline, pair]
            exits = np.flatnonzero((direction*(seen-goal) >= 0) | (direction*(seen-boundary) <= 0))
            end = at+1+int(exits[0]) if exits.size else deadline
            targets[absolute:data_start+end, pair] = direction
            available = end+6
    return targets


def replays(data, trend, breakout, first, last, *, selected=None):
    market, closes = data[:2]
    primary = (settle(market, trend, first, last), settle(market, breakout, first, last))
    result = {BASE: primary}
    for rule in SETTINGS if selected is None else selected:
        target = range_targets(closes, trend, breakout, first, last, SETTINGS[rule])
        result[rule] = (*primary, settle(market, target, first, last, margin_share=.50))
    return result


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT, fresh_seeds=tuple(range(986401, 986407)),
                   mode=ADAPTIVE_SHORT_MODE, band_transform=partial(exit_bands, settings=SHORT_SETTINGS["adaptive_slow"]))
