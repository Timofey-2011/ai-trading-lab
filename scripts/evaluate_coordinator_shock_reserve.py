"""Use part of the virtual reserve for confirmed price shocks."""

from itertools import product
from pathlib import Path

from lab.shock_replay import schedule_shock_trades, shocks_and_confirmation
from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.filtered_coordinator_signals import settle


REPORT = Path(".local/coordinator-shock-reserve.json")
SEEDS = tuple(range(928501, 928506))
SETTINGS = {f"{'follow' if follow else 'reverse'}_{threshold}_{hours}h": (follow, threshold, hours)
            for follow, threshold, hours in product((False, True), (2, 3), (8, 24))}


def replays(data, trend, breakout, first, last, *, selected=None):
    market, closes = data[:2]
    primary = (settle(market, trend, first, last), settle(market, breakout, first, last))
    result = {BASE: primary}
    shock, confirmation = shocks_and_confirmation(closes[first-168:last], market.daily_vol[first-168:last])
    start = first-168
    available = (trend[first-1:last-1] == 0) & (breakout[first-1:last-1] == 0)
    for key in SETTINGS if selected is None else selected:
        follow, threshold, hours = SETTINGS[key]
        proposal = schedule_shock_trades(shock, confirmation, first-start, last-start, threshold=threshold,
                                         holding_hours=hours, follow=follow)
        targets = trend.copy()
        targets[:] = 0
        targets[start:last] = proposal
        targets = keep_confirmed_entries(targets, available, first, last)
        result[key] = (*primary, settle(market, targets, first, last, margin_share=.50))
    return result


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT, fresh_seeds=SEEDS, compare_top_months=True)
