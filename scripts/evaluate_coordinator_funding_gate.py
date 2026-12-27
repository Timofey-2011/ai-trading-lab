"""Screen a causal entry filter for persistent adverse funding."""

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


REPORT = Path(".local/coordinator-funding-gate.json")
SETTINGS = {f"{leg}_{hours}h_{bps}bp": (leg, hours, bps/10_000)
            for leg, hours, bps in product(("trend", "breakout", "both"), (24, 72), (8, 16))}


def replays(data, trend, breakout, first, last, *, selected=None):
    market, closes = data[:2]
    current = slice(first-1, last-1)
    cache = {}

    def replay(plan):
        pattern = plan[current].tobytes()
        if pattern not in cache:
            cache[pattern] = settle(market, plan, first, last)
        return cache[pattern]

    output = {BASE: (replay(trend), replay(breakout))}
    for key in SETTINGS if selected is None else selected:
        leg, hours, ceiling = SETTINGS[key]
        # Funding reported by the decision close, as a cost per 24 hours.
        accrued = (market.funding_at_close-lag(market.funding_at_close, hours))/closes*(24/hours)
        plans = []
        for label, desired in (("trend", trend), ("breakout", breakout)):
            allowed = desired[current]*accrued[current] < ceiling
            filtered = keep_confirmed_entries(desired, allowed, first, last) if leg in (label, "both") else desired
            plans.append(replay(filtered))
        output[key] = tuple(plans)
    return output


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT, mode=ADAPTIVE_SHORT_MODE, fresh_seeds=tuple(range(1032201, 1032207)),
                   band_transform=partial(exit_bands, settings=SHORT_SETTINGS["adaptive_slow"]))
