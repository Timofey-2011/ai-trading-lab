"""Use the existing cash reserve for a capped sideways-market sleeve."""

from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag, rolling_mean
from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.filtered_coordinator_signals import settle


REPORT = Path(".local/coordinator-range-reserve.json")
SETTINGS = {
    f"range_{hours}h_{z10}z_{eff100}eff_{side}": (hours, z10/10, eff100/100, side)
    for hours, z10, eff100, side in product((48, 96), (12, 17), (9, 15), ("long", "both", "hedge"))
}


def range_targets(data, trend, breakout, first, last, settings):
    hours, threshold, max_efficiency, side = settings
    prices = np.log(data[1])
    center = rolling_mean(prices, hours)
    variance = rolling_mean(prices**2, hours)-center**2
    z = (prices-center)/np.sqrt(np.maximum(variance, 1e-10))
    path = np.cumsum(abs(prices-lag(prices, 1)), axis=0)
    efficiency = abs(prices-lag(prices, 96))/np.maximum(path-lag(path, 96), 1e-10)
    move = prices-lag(prices, 3)
    sideways = (efficiency <= max_efficiency) & (efficiency[:, :1] <= max_efficiency)
    longs = sideways & (z <= -threshold) & (move > 0)
    shorts = sideways & (z >= threshold) & (move < 0)
    if side == "hedge":
        exposure = trend+breakout
        longs &= exposure < 0
        shorts &= exposure > 0
    entries = np.where(longs, 1, np.where(shorts & (side != "long"), -1, 0))
    result = np.zeros_like(trend)
    for pair in range(entries.shape[1]):
        available = first-1
        for at in np.flatnonzero(entries[first-1:last-1, pair])+first-1:
            if at < available:
                continue
            direction = entries[at, pair]
            close_by = min(at+36, last-1)
            exit_checks = slice(at+1, close_by)
            entry = data[0].opens[at+1, pair]
            max_loss = np.clip(data[0].daily_vol[at, pair], .012, .04)
            move_from_entry = direction*(data[1][exit_checks, pair]/entry-1)
            crossed_center = direction*z[exit_checks, pair] >= 0
            broke_range = efficiency[exit_checks, pair] > max_efficiency+.08
            exits = np.flatnonzero(crossed_center | broke_range | (move_from_entry <= -max_loss))
            stop = at+1+exits[0] if exits.size else close_by
            result[at:stop, pair] = direction
            available = stop+8
    return result


def replays(data, trend, breakout, first, last, *, selected=None):
    market = data[0]
    primary = (settle(market, trend, first, last), settle(market, breakout, first, last))
    result = {BASE: primary}
    for name in SETTINGS if selected is None else selected:
        targets = range_targets(data, trend, breakout, first, last, SETTINGS[name])
        result[name] = (*primary, settle(market, targets, first, last, margin_share=.50))
    return result


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT)
