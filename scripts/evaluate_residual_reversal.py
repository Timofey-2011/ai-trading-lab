"""Fit the reversal rule on 2021–22 and compare it with the original daily rotation."""

from dataclasses import asdict
from itertools import product
from math import prod
from pathlib import Path

import numpy as np

from lab.daily_rotation import ACTIVE_SHARE, DAY, Rotation, replay, rotation_targets
from lab.residual_reversal import DAILY_VOL_TARGET, FIT_DAYS, SIZING_DAYS, Reversal, observations, schedule
from lab.walk_forward import bootstrap_days
from scripts.evaluate_daily_rotation import END, FIRST, compact, market_data, window
from scripts.evaluate_slow_trend import BUDGET, COSTS, PAIRS, STRESS, timestamp
from scripts.evaluate_walk_forward import save_report


RULES = [Reversal(*values) for values in product((2, 4), (1.0, 1.5, 2.0), (5, 10))]
PREVIOUS = Rotation(42, 50, 7)
EXTENSION = Path(".local/daily-reversal-december-spot.json")
REPORT = Path(".local/residual-reversal.json")


def screen(candles):
    train_end = window(2022)[1]
    train = {pair: rows[:train_end] for pair, rows in candles.items()}
    signals = {h: observations(train, h) for h in sorted({rule.shock_days for rule in RULES})}
    candidates = []
    for rule in RULES:
        rows = []
        for year in (2021, 2022):
            start, stop = window(year)
            targets, fractions, _ = schedule(train, signals[rule.shock_days], start, stop, rule)
            rows.append(compact(replay(train, start, targets, STRESS, BUDGET, entry_fractions=fractions)))
        candidates.append({"rule": asdict(rule), "years": rows,
                           "compound_factor": prod(1 + row["return_pct"] / 100 for row in rows)})
    return candidates


def evaluate(candles, signals, start, stop, rule):
    targets, fractions, events = schedule(candles, signals, start, stop, rule)
    candidate = replay(candles, start, targets, COSTS, BUDGET, entry_fractions=fractions)
    stress = replay(candles, start, targets, STRESS, BUDGET, entry_fractions=fractions)
    unsized = replay(candles, start, targets, COSTS, BUDGET)
    rotation = replay(candles, start, rotation_targets(candles, start, stop, PREVIOUS), COSTS, BUDGET)
    passive = [replay(candles, start, [pair] * (stop-start-1) + [None], COSTS, BUDGET) for pair in PAIRS]
    passive_net = sum(row["net_cents"] for row in passive) / len(PAIRS)
    strat_marks = np.r_[BUDGET, candidate["equity_cents"]][::28]
    prev_marks = np.r_[BUDGET, rotation["equity_cents"]][::28]
    excess = 100 * (strat_marks[1:] / strat_marks[:-1] - prev_marks[1:] / prev_marks[:-1])
    return {"start_utc": FIRST + start * DAY, "end_exclusive_utc": FIRST + stop * DAY, "days": stop - start,
            "candidate": compact(candidate), "stress": compact(stress), "rotation": compact(rotation),
            "same_entries_full_sleeve": compact(unsized), "passive_net_cents": passive_net, "cash_net_cents": 0,
            "complete_28day_blocks": len(excess), "mean_excess_vs_rotation_ci95_pp": bootstrap_days(excess),
            "trade_log": [{**trade, **event} for trade, event in zip(candidate["trade_log"], events, strict=True)]}


def main():
    archive = market_data()
    candles = archive["candles"]
    candidates = screen(candles)
    best = max(candidates, key=lambda row: row["compound_factor"])
    rule = Reversal(**best["rule"])
    report = {"source": archive["source"], "candles_sha256": archive["sha256"], "budget_cents": BUDGET,
              "active_share": ACTIVE_SHARE, "fit_days": FIT_DAYS, "sizing_days": SIZING_DAYS,
              "sleeve_daily_vol_target": DAILY_VOL_TARGET, "pairs": PAIRS, "costs": asdict(COSTS),
              "stress_costs": asdict(STRESS), "selection": "maximum compounded stressed return, 2021 and 2022",
              "validation_years": [2021, 2022], "validation": candidates, "frozen_rule": asdict(rule),
              "previous_rotation": asdict(PREVIOUS), "status": "frozen"}
    save_report(report, REPORT)
    extension = market_data(EXTENSION, END, timestamp("2026-12-14"))
    report["extension_sha256"] = extension["sha256"]
    joined = {pair: candles[pair] + extension["candles"][pair] for pair in PAIRS}
    signals = observations(joined, rule.shock_days)
    report["previously_studied_periods"] = [
        evaluate(joined, signals, *window(year), rule) for year in (2023, 2024, 2025, 2026)]
    report["new_daily_period"] = evaluate(joined, signals, len(candles[PAIRS[0]]), len(signals), rule)
    report["status"] = "completed"
    save_report(report, REPORT)
    print("Selected:", rule)
    for row in [*report["previously_studied_periods"], report["new_daily_period"]]:
        print(row["days"], "days; net/stress/rotation/passive (virtual RUB):",
              *(round(value / 100, 2) for value in (row["candidate"]["net_cents"], row["stress"]["net_cents"],
                                                     row["rotation"]["net_cents"], row["passive_net_cents"])),
              "trades:", row["candidate"]["trades"], "drawdown:", round(row["candidate"]["drawdown_pct"], 2))


if __name__ == "__main__":
    main()
