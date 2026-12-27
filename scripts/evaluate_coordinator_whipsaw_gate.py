"""Screen a causal pause after repeated directional changes."""

from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS as SHORT_SETTINGS, exit_bands
from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE


REPORT = Path(".local/coordinator-whipsaw-gate.json")
SETTINGS = {f"{leg}_{hours}h_{turns}turns": (leg, hours, turns)
            for leg, hours, turns in product(("breakout", "trend", "both"), (72, 120), (2, 3))}


def reversals(market, hours):
    # Treat a reversal as a switch between materially positive and negative 12h trends.
    strength = market.trends[12]
    signs = np.where(abs(strength) >= .65, np.sign(strength), 0)
    indices = np.arange(len(signs))[:, None]
    latest = np.maximum.accumulate(np.where(signs != 0, indices, -1), axis=0)
    previous = np.concatenate((np.full_like(latest[:1], -1), latest[:-1]), axis=0)
    preceding_sign = np.take_along_axis(signs, np.maximum(previous, 0), axis=0)
    flip = (previous >= 0) & (signs*preceding_sign < 0)
    count = np.cumsum(flip, axis=0)
    return count-lag(count, hours)


class Comparison:
    def __init__(self):
        self.market = None

    def replays(self, data, trend, breakout, first, last, *, selected=None):
        market = data[0]
        if market is not self.market:
            self.counts = {hours: reversals(market, hours) for hours in (72, 120)}
            self.market = market
        indices = slice(first-1, last-1)
        weekly = abs(market.trends[168][indices])
        cache = {}

        def replay(plan):
            signature = plan[indices].tobytes()
            if signature not in cache:
                cache[signature] = settle(market, plan, first, last)
            return cache[signature]

        rows = {BASE: (replay(trend), replay(breakout))}
        for key in SETTINGS if selected is None else selected:
            leg, hours, turns = SETTINGS[key]
            flips = self.counts[hours][indices]
            unstable = (flips >= turns) & (weekly <= .60) & (weekly[:, :1] <= .60)
            plans = []
            for label, desired in (("trend", trend), ("breakout", breakout)):
                permitted = keep_confirmed_entries(desired, ~unstable, first, last) if leg in (label, "both") else desired
                plans.append(replay(permitted))
            rows[key] = tuple(plans)
        return rows


if __name__ == "__main__":
    run_experiment(SETTINGS, Comparison().replays, REPORT, mode=ADAPTIVE_SHORT_MODE,
                   fresh_seeds=tuple(range(1044701, 1044707)), compare_top_months=True,
                   band_transform=partial(exit_bands, settings=SHORT_SETTINGS["adaptive_slow"]))
