"""Replay a slow long-and-cash strategy as a standalone paper portfolio."""

import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import replay_month, rolling_mean
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, aggregate, simulated
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_volatility_compression import BASE_EVALUATOR
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/slow-directional.json")
SETTINGS = {f"{fast}d_{slow}d_{market}": (fast*24, slow*24, market)
            for (fast, slow), market in product(((3, 10), (5, 14), (7, 21), (10, 28)),
                                                ("local", "btc", "breadth"))}


def direction_targets(levels, shape, first, last, setting):
    fast, slow, gate = setting
    result = np.zeros(shape, dtype=np.int8)
    desired = np.zeros(shape[1], dtype=bool)
    for at in range(first-1, last-1, 24):
        if at < slow-1:
            continue
        trend = levels[fast][at]-levels[slow][at]
        aligned = (trend >= .003) if gate == "local" else (
            trend[0] > 0 if gate == "btc" else np.count_nonzero(trend > 0) >= 2)
        desired = (desired & (trend >= -.002)) | ((trend >= .003) & aligned)
        result[at:min(at+24, last-1)] = desired
    return result


def compare(windows, allocations, frozen, *, selected=SETTINGS, historical=False):
    control = BASE_EVALUATOR(windows, allocations, frozen, historical=historical)
    rows = {BASE: control[BASE], **{key: [] for key in selected}}
    previous_market = None
    for data, _, month, first, last in windows:
        market, closes = data[:2]
        if market is not previous_market:
            log_price = np.log(closes)
            lengths = {hours for key in selected for hours in SETTINGS[key][:2]}
            levels = {hours: rolling_mean(log_price, hours) for hours in lengths}
            previous_market = market
        for key in selected:
            plan = direction_targets(levels, closes.shape, first, last, SETTINGS[key])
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
    save_report({"strategy": "slow long and cash", "control": ADAPTIVE_SHORT_MODE, "rules": SETTINGS,
                 "shortlisted": shortlist, "history": history, "synthetic": aggregate(runs), "runs": runs}, REPORT)


if __name__ == "__main__":
    main()
