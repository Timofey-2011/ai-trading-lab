"""Screen trailing exits on closed prices before executing the next open."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.audit_adaptive_returns import load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import HOUR, fetch, periods, timestamp
from scripts.evaluate_bounded_coordinator import simulate
from scripts.evaluate_channel_breakouts import Breakout, study_data, targets as channel_targets
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, targets as trend_targets
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/trailing-exits.json")
LIMITS = (None, .03, .06, .09)


def trail(targets, closes, opens, first, last, limit, *, side=0):
    if limit is None:
        return targets
    result = targets.copy()
    for pair in range(targets.shape[1]):
        planned = 0
        blocked = False
        best = 0
        for i in range(first, last):
            desired = targets[i-1, pair]
            if desired != planned:
                # The new entry fills at this opening. Its price is used only on later decisions.
                planned, blocked, best = desired, False, opens[i, pair]
            elif desired and not blocked and (not side or desired == side):
                close = closes[i-1, pair]
                best = max(best, close) if desired > 0 else min(best, close)
                blocked = desired * (close/best-1) <= -limit
            if blocked:
                result[i-1, pair] = 0
    return result


def simulate_sleeves(data, windows, rule, costs):
    market, closes, bands, btc_trend = data
    breakout = Breakout(336, 24, True, .025)
    series = {key: [] for key in product(("trend", "breakout"), LIMITS)}
    for month, start, stop in windows:
        planned = {
            "trend": trend_targets(market.trends[rule.fast_hours], market.trends[168], start, stop, rule),
            "breakout": channel_targets(closes, bands, btc_trend, start, stop, breakout),
        }
        for (strategy, limit), rows in series.items():
            desired = trail(planned[strategy], closes, market.opens, start, stop, limit)
            outcome = replay_month(market, desired, start, stop, 1, costs, BUDGET,
                                   forced_close=True, margin_share=1, vol_target=.025)
            rows.append({"month": month, **outcome})
    return series


def portfolio(prices, forecast, trend, breakout):
    return simulate(list(zip(prices["trend", trend], prices["breakout", breakout], strict=True)),
                    list(zip(forecast["trend", trend], forecast["breakout", breakout], strict=True)), 3, -1,
                    threshold=.5)


def main():
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    archives = [
        study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                         allow_estimate=True)["pairs"]),
        study_data(load_baskets()[0]),
    ]
    windows = [
        periods(archives[0][0], 2023, 2) + periods(archives[0][0], 2024),
        periods(archives[1][0], 2025) + periods(archives[1][0], 2026, last_month=11),
    ]
    outcomes = {}
    for name, costs in (("normal", FUTURES), ("stress", STRESS)):
        older, newer = [simulate_sleeves(data, months, rule, costs)
                        for data, months in zip(archives, windows, strict=True)]
        outcomes[name] = {key: older[key] + newer[key] for key in older}
    stressed = outcomes["stress"]
    reference = summary(span(portfolio(stressed, stressed, None, None), "2023-05", "2024-12"))
    candidates = []
    for trend, breakout in product(LIMITS, repeat=2):
        trial = summary(span(portfolio(stressed, stressed, trend, breakout), "2023-05", "2024-12"))
        eligible = trial["compounded_pct"] >= reference["compounded_pct"]
        candidates.append({"trend": trend, "breakout": breakout, "summary": trial,
                           "score": (eligible, -trial["negative"] if eligible else 0, trial["compounded_pct"])})
    winner = max(candidates, key=lambda x: x["score"])
    print("Selected:", winner)
    results = {}
    for case, prices in outcomes.items():
        results[case] = {}
        for label, limits in (("baseline", (None, None)), ("selected", (winner["trend"], winner["breakout"])),
                              ("both_6pct", (.06, .06))):
            rows = portfolio(prices, stressed, *limits)
            results[case][label] = {"series": rows, "test": summary(span(rows, "2025-01", "2026-11")),
                                    "2026": summary(span(rows, "2026-01", "2026-11"))}
            print(case, label, [(name, d["negative"], round(d["compounded_pct"], 2))
                                for name, d in results[case][label].items() if name != "series"])
    save_report({"selection_utc": ["2023-05", "2024-12"], "test_utc": ["2025-01", "2026-11"],
                 "winner": winner, "candidates": candidates, "results": results}, REPORT)


if __name__ == "__main__":
    main()
