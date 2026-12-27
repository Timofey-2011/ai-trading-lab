"""Causal proposals for short virtual trades after sharp price moves."""

import numpy as np

from .intraday_evolution import lag


def shocks_and_confirmation(closes, daily_vol):
    log_price = np.log(closes)
    # Six hours ending just before the confirmation hour, scaled by pre-shock volatility.
    before_shock = lag(daily_vol, 7)
    shock = (lag(log_price, 1) - lag(log_price, 7)) / np.maximum(before_shock / 2, 1e-10)
    confirmation = (log_price - lag(log_price, 1)) / np.maximum(before_shock / np.sqrt(24), 1e-10)
    return shock, confirmation


def schedule_shock_trades(shock, confirmation, first, last, *, threshold, holding_hours, follow):
    """Observe every four hours and schedule an entry at the next open."""
    targets = np.zeros_like(shock, dtype=np.int8)
    next_entry = np.full(shock.shape[1], first, dtype=int)
    for opening in range(first, last - holding_hours + 1, 4):
        i = opening - 1
        direction = np.sign(shock[i]) * (1 if follow else -1)
        eligible = ((np.abs(shock[i]) >= threshold) & (direction*confirmation[i] >= .25)
                    & (next_entry <= opening))
        end = opening + holding_hours
        targets[i:end-1, eligible] = direction[eligible]
        next_entry[eligible] = end + 4
    return targets
