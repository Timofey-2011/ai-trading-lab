"""Replay confirmed false breakouts using the coordinator's virtual cash reserve."""

from itertools import product
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.filtered_coordinator_signals import settle


REPORT = Path(".local/coordinator-confirmed-false-break.json")
RETURN_WINDOW = 12
SETTINGS = {
    f"channel_{hours}h_{margin}bp_{hold}h_{scope}": (hours, margin/10_000, hold, scope)
    for hours, margin, hold, scope in product((24, 48, 96), (10, 25), (24, 48), ("all", "hedge"))
}


def confirmed_targets(closes, trend, breakout, first, last, settings):
    """Freeze the range at the break and enter after two closed candles inside."""
    hours, margin, hold, scope = settings
    result = np.zeros_like(trend)
    start, stop = first-1, last-1
    for pair, prices in enumerate(closes.T):
        windows = sliding_window_view(prices[start-hours:stop-1], hours)
        highs, lows = windows.max(axis=1), windows.min(axis=1)
        seen = prices[start:stop]
        prior = prices[start-1:stop-1]
        upper_break = (seen > highs*(1+margin)) & (prior <= highs)
        lower_break = (seen < lows*(1-margin)) & (prior >= lows)
        confirmations = []
        for offset in np.flatnonzero(upper_break | lower_break):
            at = start+offset
            high, low = highs[offset], lows[offset]
            direction = -1 if upper_break[offset] else 1
            boundary = high if direction < 0 else low
            inside = np.flatnonzero(direction*(prices[at+1:min(at+RETURN_WINDOW+1, stop)]-boundary) > 0)
            if not inside.size:
                continue
            returned = at+1+inside[0]
            confirmed = returned+1
            if confirmed >= stop or direction*(prices[confirmed]-prices[returned]) <= 0:
                continue
            target = (high+low)/2
            if direction*(target-prices[confirmed]) <= 0:
                continue
            if scope == "hedge" and direction*(trend[confirmed, pair]+breakout[confirmed, pair]) >= 0:
                continue
            confirmations.append((confirmed, at, direction, boundary, target))

        available = start
        for confirmed, _, direction, boundary, target in sorted(confirmations):
            if confirmed < available:
                continue
            deadline = min(confirmed+hold, stop)
            later = prices[confirmed+1:deadline]
            hit = np.flatnonzero((direction*(later-target) >= 0) | (direction*(later-boundary) <= 0))
            exit_at = confirmed+1+hit[0] if hit.size else deadline
            result[confirmed:exit_at, pair] = direction
            available = exit_at+6
    return result


def replays(data, trend, breakout, first, last, *, selected=None, settle_leg=settle):
    market, closes = data[:2]
    primary = (settle_leg(market, trend, first, last), settle_leg(market, breakout, first, last))
    result = {BASE: primary}
    for name in SETTINGS if selected is None else selected:
        targets = confirmed_targets(closes, trend, breakout, first, last, SETTINGS[name])
        result[name] = (*primary, settle_leg(market, targets, first, last, margin_share=.50))
    return result


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT)
