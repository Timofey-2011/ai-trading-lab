"""Test a separately collateralized weak-market short sleeve."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.audit_adaptive_returns import load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import HOUR, fetch, periods, timestamp
from scripts.evaluate_coordinator_confirmation import REPORT as COORDINATOR
from scripts.evaluate_monthly_diversification import blend
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/bear-sleeve.json")


def bearish_targets(slow, fast, start, stop, threshold):
    """Evaluate BTC and breadth on the prior closed hour; execute at the following open."""
    signals = np.zeros_like(slow, dtype=np.int8)
    held = np.zeros(slow.shape[1], dtype=bool)
    for i in range(start-1, stop-1, 24):
        falling_market = slow[i, 0] <= -threshold and np.count_nonzero(slow[i] < 0) > slow.shape[1]//2
        # Market weakness gates entry; recovery in the held asset returns its sleeve to cash.
        eligible = (slow[i] < 0) & (fast[i] < 0)
        held = eligible & (held | falling_market)
        signals[i:min(i+24, stop-1)] = -held.astype(np.int8)
    return signals


def run(market, months, costs, threshold):
    return [{"month": label, **replay_month(
        market, bearish_targets(market.trends[168], market.trends[24], start, stop, threshold),
        start, stop, 1, costs, BUDGET, forced_close=True, margin_share=.6, vol_target=.025)}
        for label, start, stop in months]


def main():
    history = study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                               allow_estimate=True)["pairs"])[0]
    recent = study_data(load_baskets()[0])[0]
    earlier = periods(history, 2023, 2) + periods(history, 2024)
    later = periods(recent, 2025) + periods(recent, 2026, last_month=11)
    control = json.loads(COORDINATOR.read_text(encoding="utf-8"))["results"]
    stressed_base = control["stress"]["selected"]["series"]
    validation = ("2023-02", "2024-12")
    reference = summary(span(stressed_base, *validation))
    candidates = []
    for threshold in (.4, .6, .8):
        shorts = run(history, earlier, STRESS, threshold)
        for share in (.1, .2, .3):
            stats = summary(blend(stressed_base, shorts, share))
            eligible = stats["compounded_pct"] >= reference["compounded_pct"]
            candidates.append({"threshold": threshold, "share": share, "selection": stats,
                               "score": (eligible, -stats["negative"] if eligible else 0, stats["compounded_pct"])})
    winner = max(candidates, key=lambda x: x["score"])
    print("Selected:", winner)
    results = {}
    weak_months = {"2026-01", "2026-02", "2026-07"}
    for case, costs in (("normal", FUTURES), ("stress", STRESS)):
        base = span(control[case]["selected"]["series"], "2025-01", "2026-11")
        shorts = run(recent, later, costs, winner["threshold"])
        mixed = blend(base, shorts, winner["share"])
        results[case] = {"baseline": summary(base), "mixed": summary(mixed), "short_sleeve": summary(shorts),
                         "series": mixed, "weak_months": [
                             {"month": a["month"], "baseline_pct": a["return_pct"], "mixed_pct": b["return_pct"],
                              "short_sleeve_pct": h["return_pct"], "short_trades": h["trades"]}
                             for a, b, h in zip(base, mixed, shorts, strict=True) if a["month"] in weak_months]}
        print(case, [(key, round(results[case][key]["compounded_pct"], 2), results[case][key]["negative"])
                     for key in ("baseline", "mixed", "short_sleeve")], results[case]["weak_months"])
    save_report({"selection_utc": list(validation), "test_utc": ["2025-01", "2026-11"],
                 "winner": winner, "candidates": candidates, "results": results}, REPORT)


if __name__ == "__main__":
    main()
