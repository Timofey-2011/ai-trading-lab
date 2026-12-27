"""Screen a standalone volatility-compression breakout in the paper simulator."""

import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag, replay_month, rolling_mean
from scripts.evaluate_channel_breakouts import channels
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS as SHORT_SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, aggregate, evaluate, simulated
from scripts.evaluate_coordinator_relative_pairs import control_replays
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/volatility-compression.json")
SETTINGS = {f"{hours}h_{ratio}pct_{hold}h": (hours, ratio/100, hold)
            for hours, ratio, hold in product((24, 48, 96), (70, 90), (48, 96))}
BASE_EVALUATOR = partial(evaluate, exit_candidates=control_replays,
                         band_transform=partial(exit_bands, settings=SHORT_SETTINGS["adaptive_slow"]))


def compression_features(closes):
    log_price = np.log(closes)
    change = log_price-lag(log_price, 1)
    fast = np.sqrt(rolling_mean(change**2, 24))
    slow = np.sqrt(rolling_mean(change**2, 168))
    tightness = lag(fast, 2)/np.maximum(lag(slow, 2), 1e-10)
    return log_price, tightness, channels(log_price, {24, 48, 96})


def targets(features, first, last, settings):
    log, tightness, levels = features
    hours, ratio, hold = settings
    high, low = levels[hours]
    prior = lag(log, 1)
    # Freeze the breakout boundary from before the first of the two confirmations.
    top, bottom = lag(high, 1), lag(low, 1)
    long = (prior > top) & (log > top+.001)
    short = (prior < bottom) & (log < bottom-.001)
    directions = np.where(tightness <= ratio, long.astype(np.int8)-short.astype(np.int8), 0)
    result = np.zeros(log.shape, dtype=np.int8)
    start, stop = first-1, last-1
    for pair in range(log.shape[1]):
        available = max(start, 170)
        candidates = np.flatnonzero(directions[start:stop, pair])+start
        for at in candidates:
            if at < available:
                continue
            sign = directions[at, pair]
            boundary = top[at, pair] if sign > 0 else bottom[at, pair]
            width = max(top[at, pair]-bottom[at, pair], .006)
            deadline = min(at+hold, stop)
            movement = sign*(log[at:deadline, pair]-log[at, pair])
            peak = np.maximum.accumulate(movement)
            fails = sign*(log[at:deadline, pair]-boundary) <= 0
            drawdown = peak-movement >= np.clip(.55*width, .008, .035)
            exits = np.flatnonzero(fails | drawdown)
            end = at+int(exits[0]) if exits.size else deadline
            result[at:end, pair] = sign
            available = end+12
    return result


def compare(windows, allocations, frozen, *, selected=SETTINGS, historical=False):
    reference = BASE_EVALUATOR(windows, allocations, frozen, historical=historical)
    rows = {BASE: reference[BASE], **{key: [] for key in selected}}
    previous_market = None
    for data, _, month, first, last in windows:
        market, closes = data[:2]
        if market is not previous_market:
            features = compression_features(closes)
            previous_market = market
        for key in selected:
            plan = targets(features, first, last, SETTINGS[key])
            result = replay_month(market, plan, first, last, 1, STRESS, BUDGET, forced_close=True,
                                  margin_share=.75, vol_target=.025, include_equity=True)
            rows[key].append({"month": month, "return_pct": result["return_pct"], "trades": result["trades"],
                              "hourly_factors": [value/BUDGET for value in result["equity_cents"]]})
    return rows


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = compare(list(historical_windows()), allocations, frozen, historical=True)
    history = {key: {label: score(months, *span) for label, span in WINDOWS.items()} for key, months in rows.items()}
    shortlist = sorted(SETTINGS, key=lambda rule: history[rule]["development"]["annualized_pct"], reverse=True)[:3]
    for key in (BASE, *shortlist):
        print(key, [(label, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2))
                    for label, result in history[key].items()], flush=True)
    runs = simulated(frozen, tuple(range(1028801, 1028807)), evaluator=partial(compare, selected=shortlist))
    save_report({"strategy": "volatility compression", "control": ADAPTIVE_SHORT_MODE, "rules": SETTINGS,
                 "shortlisted": shortlist, "history": history, "synthetic": aggregate(runs), "runs": runs}, REPORT)


if __name__ == "__main__":
    main()
