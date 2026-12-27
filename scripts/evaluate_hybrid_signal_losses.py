"""Audit directional errors and test causal entry and exit changes in the primary hybrid."""

import json
from argparse import ArgumentParser
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.evaluate_breakout_ml_exit import primary_exit_signals
from scripts.evaluate_channel_breakouts import targets as breakout_targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_costs import BREAKOUT_ENTRY_CUTOFF_HOURS, no_late_entries
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_hybrid import REFINEMENT, REFINEMENT_REPORT, REFINEMENTS, exit_and_entry_levels
from scripts.evaluate_coordinator_netting import CHANNEL_RULE, MODES, ORIGINAL, Rule, exit_masks, targets as trend_targets
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.evaluate_primary_allocation import PRIMARY_MODE, REPORT as ALLOCATION_REPORT


REPORT = Path(".local/hybrid-signal-losses.json")
DEFENSIVE_REPORT = Path(".local/hybrid-defensive-refinement.json")
ADAPTIVE_REPORT = Path(".local/hybrid-defensive-adaptive.json")
DEFENSIVE_BASE = "breadth_50bp_24h"
HALF_PERCENT = "breadth_or_strong_btc_50bp_12h"
THREE_QUARTER_PERCENT = "breadth_or_strong_btc_75bp_12h"
DEFENSIVE_RULES = {
    f"{gate}_{basis_points}bp_{hours}h": (gate, basis_points/10_000, hours)
    for gate, basis_points, hours in product(
        ("breadth", "breadth_or_strong_btc"), (25, 50, 75), (12, 24, 36)
    )
}
ADAPTIVE_RULES = {
    **{key: DEFENSIVE_RULES[key] for key in (HALF_PERCENT, THREE_QUARTER_PERCENT)},
    **{f"{gate}_vol_{fraction}": (gate, f"vol_{fraction}", 12)
       for gate, fraction in product(("breadth_or_strong_btc", "breadth_or_confirmed_btc"), (20, 30, 40))},
    "confirmed_btc_50bp": ("breadth_or_confirmed_btc", .005, 12),
    "confirmed_btc_75bp": ("breadth_or_confirmed_btc", .0075, 12),
    "long_50bp_short_75bp": ("breadth_or_strong_btc", "split_50_75", 12),
    "long_75bp_short_50bp": ("breadth_or_strong_btc", "split_75_50", 12),
    "btc_25bp_confirmed": ("breadth_or_strong_btc", "btc_25", 12),
    "btc_50bp_confirmed": ("breadth_or_strong_btc", "btc_50", 12),
}
VARIANTS = ("primary", "breakout_breadth", "breakout_btc_momentum", "breakout_coin_momentum",
            "trend_breadth", "trend_btc_momentum", "close_failed_break", "close_failed_break_with_btc",
            "breadth_and_close_failed_break", "trend_breadth_and_close_failed_break_with_btc")
PERIODS = {"full": ("2020-10", "2026-11"), "early": ("2020-10", "2024-12"),
           "recent": ("2025-01", "2026-11"), "2026": ("2026-01", "2026-11"), "2022": ("2022-01", "2022-12")}


def exit_on_failed_break(signals, data, bands, first, last, require_btc, *, adverse_move=.005, review_until=24,
                         btc_adverse_move=0, retry_delay=0, failures=None):
    """Exit only after a closed candle returns through the boundary seen at entry."""
    market, closes = data[:2]
    high, low = bands[336]
    output = signals.copy()
    previous = np.zeros(closes.shape[1], dtype=int)
    boundary = np.zeros_like(previous, dtype=float)
    entry = np.full_like(previous, first)
    stopped = np.zeros_like(previous, dtype=bool)
    retry_at = np.zeros((2, len(previous)), dtype=int)
    pairs = np.arange(len(previous))
    for i in range(first-1, last-1, 6):
        desired = signals[i]
        changed = desired != previous
        entry[changed] = i+1
        boundary[changed] = np.where(desired > 0, high[i], low[i])[changed]
        stopped[changed] = False
        if retry_delay:
            side = (desired > 0).astype(int)
            stopped[changed] = ((desired != 0) & (i+1 < retry_at[side, pairs]))[changed]
        active = (desired != 0) & (i+1-entry >= 6) & (i+1-entry <= review_until)
        if active.any():
            assets = np.flatnonzero(active)
            if isinstance(adverse_move, tuple):
                threshold = np.where(desired[active] > 0, *adverse_move)
            else:
                threshold = adverse_move if np.isscalar(adverse_move) else adverse_move[entry[active]-1, assets]
            wrong_way = desired[active]*(closes[i, active]/market.opens[entry[active], assets]-1) <= -threshold
            failed = (desired[active]*(closes[i, active]-boundary[active]) < 0) & wrong_way
            if require_btc:
                failed &= desired[active]*(closes[i, 0]/market.opens[entry[active], 0]-1) < -btc_adverse_move
            if retry_delay or failures is not None:
                new_failures = failed & ~stopped[active]
                blocked = assets[new_failures]
                if retry_delay:
                    retry_at[(desired[blocked] > 0).astype(int), blocked] = i+1+retry_delay
                if failures is not None:
                    for pair in blocked:
                        failures[i, int(pair)] = int(desired[pair]), float(boundary[pair])
            stopped[active] |= failed
        output[i:min(i+6, last-1)] = np.where(stopped, 0, desired)
        previous = desired
    return output


def market_breadth(market, *, pairs=None):
    day_trend = market.trends[24][:, :pairs]
    return np.where((day_trend > 0).sum(axis=1, keepdims=True) >= 2, 1,
                    np.where((day_trend < 0).sum(axis=1, keepdims=True) >= 2, -1, 0))


def defensive_entry_gates(market, *, breadth_pairs=None):
    gate = market_breadth(market, pairs=breadth_pairs) > 0
    day_trend = market.trends[24]
    btc_strength = (day_trend[:, :1] > .75) & (market.trends[48][:, :1] > 0)
    return {"breadth": gate, "breadth_or_strong_btc": gate | btc_strength,
            "breadth_or_confirmed_btc": gate | (btc_strength & (day_trend > 0))}


def guarded_trend(data, rule, bands, first, last, entry_allowed=None):
    market, closes = data[:2]
    guard, cadence = exit_masks(market, closes, bands, rule)["shock_weak_fast_6h"]
    return trend_targets(market.trends[rule.fast_hours], market.trends[168], first, last, rule,
                         entry_allowed=entry_allowed, exit_guard=guard, exit_review_hours=cadence)


def breakout_signals(data, bands, first, last, entry_direction=None, failed_break=False, require_btc=False,
                     *, settled=True, **exit_options):
    market, closes, _, btc_trend = data
    signals = breakout_targets(closes, bands, btc_trend, first, last, CHANNEL_RULE,
                               entry_direction=entry_direction, **MODES["short_fast_break_1pct"])
    if settled:
        signals = no_late_entries(signals, first, last, BREAKOUT_ENTRY_CUTOFF_HOURS)
    if failed_break:
        signals = exit_on_failed_break(signals, data, bands, first, last, require_btc, **exit_options)
    return primary_exit_signals(signals, market, closes, first, last)


def outcomes(data, rule, bands, first, last, *, defensive_rules=None):
    market = data[0]
    day_trend = market.trends[24]
    breadth = market_breadth(market)
    btc_momentum = np.sign(market.trends[6][:, :1])
    breakout_gates = {"breakout_breadth": breadth, "breakout_btc_momentum": btc_momentum,
                      "breakout_coin_momentum": np.sign(day_trend)}
    trend_gates = {"trend_breadth": breadth > 0, "trend_btc_momentum": btc_momentum > 0}
    breakout_gates["breadth_and_close_failed_break"] = breadth

    def settle(signal):
        return replay_month(market, signal, first, last, 1, STRESS, BUDGET, forced_close=True,
                            margin_share=1, vol_target=.025, trade_details=True)

    def trend(gate):
        return settle(guarded_trend(data, rule, bands, first, last, gate))

    def breakout(gate, failed_break=False, require_btc=False, **exit_options):
        return settle(breakout_signals(data, bands, first, last, gate, failed_break, require_btc, **exit_options))

    base_trend, base_breakout = trend(None), breakout(None)
    yield "primary", base_trend, base_breakout
    if defensive_rules is not None:
        gates = defensive_entry_gates(market)
        trend_results = {name: trend(gates[name]) for name in {entry_gate for entry_gate, *_ in defensive_rules.values()}}
        exits = {}
        for name, (entry_gate, adverse_move, review_until) in defensive_rules.items():
            options = (adverse_move, review_until)
            if options not in exits:
                threshold, btc_threshold = exit_thresholds(adverse_move, market.daily_vol)
                exits[options] = breakout(None, True, True, adverse_move=threshold, review_until=review_until,
                                          btc_adverse_move=btc_threshold)
            yield name, trend_results[entry_gate], exits[options]
        return
    for name in VARIANTS[1:]:
        trend_key, combined = name.split("_and_", 1) if name.startswith("trend_breadth_and_") else (name, None)
        trend_result = trend(trend_gates[trend_key]) if trend_key in trend_gates else base_trend
        breakout_key = combined or name
        failed_break = "close_failed_break" in breakout_key
        breakout_result = base_breakout
        if failed_break or breakout_key in breakout_gates:
            breakout_result = breakout(breakout_gates.get(breakout_key), failed_break, breakout_key.endswith("with_btc"))
        yield name, trend_result, breakout_result


def exit_thresholds(rule, volatility):
    if not isinstance(rule, str):
        return rule, 0
    kind, *values = rule.split("_")
    if kind == "vol":
        return np.clip(volatility*int(values[0])/100, .0035, .012), 0
    if kind == "split":
        return tuple(int(value)/10_000 for value in values), 0
    if kind == "btc":
        return .005, int(values[0])/10_000
    raise ValueError(f"Unknown exit threshold {rule}")


def score(rows):
    totals = diagnostics(rows)
    for key in ("price_pp", "cost_pp", "funding_pp", "price_losing_trades", "net_losing_trades", "trades"):
        totals[key] = sum(row[key] for row in rows)
    return totals


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refine-defensive", action="store_true")
    mode.add_argument("--adaptive-defensive", action="store_true")
    args = parser.parse_args()
    defensive_rules = ADAPTIVE_RULES if args.adaptive_defensive else DEFENSIVE_RULES if args.refine_defensive else None
    allocations = json.loads(ALLOCATION_REPORT.read_text(encoding="utf-8"))[PRIMARY_MODE]["monthly"]
    reference = json.loads(REFINEMENT_REPORT.read_text(encoding="utf-8"))["monthly"][REFINEMENT]
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    names = ("primary", *defensive_rules) if defensive_rules is not None else VARIANTS
    monthly = {key: [] for key in names}
    previous = None
    for i, (data, _, month, first, last) in enumerate(historical_windows()):
        row = allocations[i]
        if row["month"] != month or reference[i]["month"] != month:
            raise ValueError(f"Unmatched month {month}")
        if data[0] is not previous:
            bands = exit_and_entry_levels(data, {REFINEMENT: REFINEMENTS[REFINEMENT]})[REFINEMENT]
            previous = data[0]
        for name, trend, breakout in outcomes(data, frozen, bands, first, last, defensive_rules=defensive_rules):
            shares = (row["trend_weight"], 1-row["trend_weight"])
            scale = row["invested_share"]*100/BUDGET
            legs = [(weight, trade) for weight, result in zip(shares, (trend, breakout), strict=True)
                    for trade in result["trade_log"]]
            pnl = {key: scale*sum(weight*trade[field] for weight, trade in legs) for key, field in
                   (("return_pct", "net_cents"), ("price_pp", "price_pnl_cents"),
                    ("cost_pp", "cost_cents"), ("funding_pp", "funding_cents"))}
            if name == "primary" and not isclose(pnl["return_pct"], reference[i]["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Unmatched hybrid return in {month}")
            monthly[name].append({"month": month, **pnl, "trades": len(legs),
                                  "price_losing_trades": sum(trade["price_pnl_cents"] < 0 for _, trade in legs),
                                  "net_losing_trades": sum(trade["net_cents"] < 0 for _, trade in legs)})
    scores = {key: {period: score([row for row in rows if start <= row["month"] <= end])
                    for period, (start, end) in PERIODS.items()} for key, rows in monthly.items()}
    report = {"scores": scores, "monthly": monthly}
    if args.refine_defensive:
        original = json.loads(REPORT.read_text(encoding="utf-8"))["monthly"]["trend_breadth_and_close_failed_break_with_btc"]
        if monthly[DEFENSIVE_BASE] != original:
            raise ValueError("Defensive baseline does not match the saved experiment")
        base = scores[DEFENSIVE_BASE]["early"]
        eligible = [name for name in DEFENSIVE_RULES
                    if scores[name]["early"]["month_end_drawdown_pct"] <= base["month_end_drawdown_pct"] + 1e-9
                    and scores[name]["early"]["negative"] <= base["negative"]]
        selected = max(eligible, key=lambda name: scores[name]["early"]["annualized_pct"])
        report.update(selected=selected, defensive_baseline=DEFENSIVE_BASE, rules=DEFENSIVE_RULES,
                      selection_period=PERIODS["early"])
        print("Selected:", selected, flush=True)
    if args.adaptive_defensive:
        controls = json.loads(DEFENSIVE_REPORT.read_text(encoding="utf-8"))["monthly"]
        for key in (HALF_PERCENT, THREE_QUARTER_PERCENT):
            if monthly[key] != controls[key]:
                raise ValueError(f"{key} does not match the saved experiment")
        base = scores[HALF_PERCENT]["early"]
        eligible = [name for name in ADAPTIVE_RULES if name not in (HALF_PERCENT, THREE_QUARTER_PERCENT)
                    and scores[name]["early"]["month_end_drawdown_pct"] <= base["month_end_drawdown_pct"] + 1e-9
                    and scores[name]["early"]["negative"] <= base["negative"]]
        selected = max(eligible, key=lambda name: scores[name]["early"]["annualized_pct"], default=None)
        report.update(selected=selected, rules=ADAPTIVE_RULES, selection_period=PERIODS["early"])
        print("Selected:", selected, flush=True)
    path = ADAPTIVE_REPORT if args.adaptive_defensive else DEFENSIVE_REPORT if args.refine_defensive else REPORT
    save_report(report, path)
    for key, periods in scores.items():
        print(key, [(window, round(periods[window]["annualized_pct"], 2), periods[window]["negative"],
                     round(periods[window]["month_end_drawdown_pct"], 2)) for window in PERIODS], flush=True)


if __name__ == "__main__":
    main()
