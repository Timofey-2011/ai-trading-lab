"""Replay two-speed trend agreement and audit directional errors after costs."""

from dataclasses import asdict, dataclass
from itertools import product
from math import fsum
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.audit_adaptive_returns import load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import HOUR, PAIRS, digest, fetch, periods, timestamp
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_channel_expansion import performance
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report
from lab.intraday_evolution import replay_month


REPORT = Path(".local/trend-agreement.json")


@dataclass(frozen=True)
class Rule:
    fast_hours: int
    review_hours: int
    threshold: float
    market_filter: bool
    long_only: bool


def targets(fast, slow, start, stop, rule, *, confirm_entry=False, max_fast_score=None, entry_allowed=None,
            exit_guard=None, exit_review_hours=None):
    """Make decisions using completed candles and tolerate one weak review while holding."""
    step = exit_review_hours or rule.review_hours
    if step < 1 or rule.review_hours % step:
        raise ValueError("Exit reviews must divide the regular review interval")
    signals = np.zeros_like(slow, dtype=np.int8)
    held = np.zeros(slow.shape[1], dtype=np.int8)
    weak = np.zeros(slow.shape[1], dtype=bool)
    previous_proposal = np.zeros(slow.shape[1], dtype=np.int8)
    for i in range(start-1, stop-1, step):
        guarded = (held != 0) & exit_guard[i] if exit_guard is not None else np.zeros_like(weak)
        if (i-(start-1)) % rule.review_hours:
            held[guarded] = 0
            weak[guarded] = False
            signals[i:min(i+step, stop-1)] = held
            continue
        long_trend = np.sign(slow[i])
        agrees = (np.sign(fast[i]) == long_trend) & (np.abs(slow[i]) >= rule.threshold)
        if rule.market_filter:
            agrees &= long_trend == long_trend[0]
        if rule.long_only:
            agrees &= long_trend > 0
        proposal = np.where(agrees, long_trend, 0)
        enters = agrees.copy()
        if confirm_entry:
            enters &= proposal == previous_proposal
        if max_fast_score is not None:
            enters &= np.abs(fast[i]) <= max_fast_score
        if entry_allowed is not None:
            enters &= entry_allowed[i]
        exit_now = guarded | ((held != 0) & ((held != long_trend) | (weak & ~agrees)))
        held = np.where(exit_now, 0, np.where((held == 0) & enters, long_trend, held))
        weak = (held != 0) & ~agrees
        previous_proposal = proposal
        signals[i:min(i+step, stop-1)] = held
    return signals


def replay(market, months, costs, rule, *, details=False, confirm_entry=False, max_fast_score=None, margin_share=.60):
    rows = []
    for label, start, stop in months:
        signals = targets(market.trends[rule.fast_hours], market.trends[168], start, stop, rule,
                          confirm_entry=confirm_entry, max_fast_score=max_fast_score)
        row = replay_month(market, signals, start, stop, 1, costs, BUDGET, details=details,
                           forced_close=True, vol_target=.025, trade_details=details, margin_share=margin_share)
        rows.append({"month": label, **row})
    return rows


def attribution(rows):
    trades = [trade for row in rows for trade in row["trade_log"]]
    return {name: {"number": len(group),
                   **{key: fsum(t[key] for t in group) for key in
                      ("price_pnl_cents", "cost_cents", "funding_cents", "net_cents")}}
            for name, group in (("price_wrong", [t for t in trades if t["price_pnl_cents"] < 0]),
                                ("positive_price_net_loss", [t for t in trades if t["price_pnl_cents"] >= 0 > t["net_cents"]]),
                                ("net_nonnegative", [t for t in trades if t["net_cents"] >= 0]))}


def main():
    history = study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                               allow_estimate=True)["pairs"])
    primary, wide, _ = load_baskets()
    core, expanded = study_data(primary), study_data(wide)
    validation = periods(core[0], 2025)
    candidates = []
    for settings in product((24, 48), (6, 24), (.4, .65), (False, True), (False, True)):
        rule = Rule(*settings)
        rows = replay(core[0], validation, STRESS, rule)
        stats = performance(rows)
        halves = [mean(row["return_pct"] for row in segment) for segment in (rows[:6], rows[6:])]
        candidates.append({"rule": asdict(rule), "validation": stats, "half_means_pct": halves,
                           "score": (min(halves) > 0, stats["compounded_pct"], min(halves))})
    winner = max(candidates, key=lambda row: row["score"])
    print("Frozen:", winner, flush=True)
    picked = Rule(**winner["rule"])
    report = {"source": "binance-usdm-perpetual", "budget_cents": BUDGET, "pairs": PAIRS,
              "earlier_snapshot_sha256": digest(EARLY), "selection_year": 2025, "test_year": 2026,
              "winner": winner, "candidates": candidates, "results": {}}
    for label, data, year, last in (("core_2024", history, 2024, 12), ("core_2025", core, 2025, 12),
                                    ("core_2026", core, 2026, 11), ("expanded_2026", expanded, 2026, 11)):
        months = periods(data[0], year, last_month=last)
        cases = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS)):
            previous = breakout(data, months, Breakout(336, 24, True, .025), costs,
                               details=True, trade_details=True)["series"]
            new = replay(data[0], months, costs, picked, details=True)
            cases[case] = {key: {"summary": performance(rows), "attribution": attribution(rows), "series": rows}
                           for key, rows in (("previous", previous), ("agreement", new))}
            print(label, case, [(k, round(v["summary"]["compounded_pct"], 2), v["summary"]["trades"])
                                for k, v in cases[case].items()], flush=True)
        report["results"][label] = cases
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
