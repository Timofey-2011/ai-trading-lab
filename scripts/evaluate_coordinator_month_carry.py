"""Replay existing positions through the monthly settlement gap."""

import json
from math import isclose, prod
from pathlib import Path

import numpy as np

from lab.trend_research import HOUR
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule, execution_cost
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-month-carry.json")


def keep_open_positions(original, extended, last, boundary):
    """Keep the original plan until settlement and allow only existing trades beyond it."""
    plan = original.copy()
    held = original[last-2]
    proposed = extended[last-1:boundary-1]
    still_held = np.logical_and.accumulate(proposed == held, axis=0)
    plan[last-1:boundary-1] = np.where(still_held, held, 0)
    return plan


def positions_at(legs, time, event):
    positions = {}
    timestamp = f"{event}_utc"
    quote = f"{event}_reference"
    for sleeve, (weight, result) in enumerate(legs):
        for trade in result["trade_log"]:
            if trade[timestamp] != time or trade["forced_exit"] and event == "exit":
                continue
            key = sleeve, trade["pair_index"], trade["direction"]
            positions[key] = weight*trade["quantity"], trade[quote]
    return positions


def carry_savings(exiting, entering, capital_ratio):
    saved = 0.
    matched = 0
    for key in exiting.keys() & entering.keys():
        old_qty, old_quote = exiting[key]
        new_qty, quote = entering[key]
        if not isclose(old_quote, quote, rel_tol=1e-10):
            continue
        quantity = min(old_qty*capital_ratio, new_qty)
        if quantity > 0:
            saved += execution_cost(quantity, quote, STRESS)+execution_cost(-quantity, quote, STRESS)
            matched += 1
    return saved, matched


def portfolio(legs):
    equity = 1-sum(weight for weight, _ in legs)
    equity += sum(weight*np.asarray(row["equity_cents"])/BUDGET for weight, row in legs)
    return {"return_pct": float(100*(equity[-1]-1)), "hourly_factors": equity.tolist(),
            "trades": sum(result["trades"] for _, result in legs)}


def run(windows, allocations, frozen):
    rows = {key: [] for key in ("current", "hold_to_boundary", "carry_matching")}
    previous_market = None
    exits, exit_time, capital_ratio = {}, None, 1.
    for (data, _, month, first, last), allocation in zip(windows, allocations, strict=True):
        if allocation["month"] != month:
            raise ValueError(f"Unmatched month {month}")
        market = data[0]
        if market is not previous_market:
            bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data)
            btc_gate = weekly_reversal_gate(market)
            previous_market = market
        weighted = [allocation["invested_share"]*weight
                    for weight in (allocation["trend_weight"], 1-allocation["trend_weight"])]

        def targets(stop):
            trend, breakout = signals(data, frozen, bands, gates, first, stop, allocation)
            return keep_confirmed_entries(trend, btc_gate[first-1:stop-1], first, stop), breakout

        def replay(plans, stop):
            return [(weight, settle(market, plan, first, stop, fill_details=True))
                    for weight, plan in zip(weighted, plans, strict=True)]

        original = targets(last)
        baseline = portfolio(replay(original, last))
        if not isclose(baseline["return_pct"], allocation["return_pct"], abs_tol=1e-9):
            raise ValueError(f"Published control differs in {month}")
        boundary = last+24
        covered = boundary < len(market.times) and market.times[boundary] == market.times[last]+24*HOUR
        stop = boundary if covered else last
        plans = tuple(keep_open_positions(before, after, last, boundary)
                      for before, after in zip(original, targets(boundary), strict=True)) if covered else original
        held = replay(plans, stop)
        extended = portfolio(held)
        start_time = market.times[first]
        entries = positions_at(held, start_time, "entry")
        saved, matched = carry_savings(exits, entries, capital_ratio) if start_time == exit_time else (0., 0)
        extra = saved/BUDGET
        carried = {**extended, "return_pct": extended["return_pct"]+100*extra,
                   "hourly_factors": [factor+extra for factor in extended["hourly_factors"]]}
        exit_time = market.times[stop]
        exits = positions_at(held, exit_time, "exit") if covered else {}
        capital_ratio = 1/(1+carried["return_pct"]/100)
        continued = sum(np.count_nonzero(plan[last-1]) for plan in plans) if covered else 0
        rows["current"].append({"month": month, **baseline})
        rows["hold_to_boundary"].append({"month": month, **extended, "covered": bool(covered),
                                         "continued_positions": int(continued)})
        rows["carry_matching"].append({"month": month, **carried, "covered": bool(covered),
                                       "continued_positions": int(continued), "matched": matched, "saved_cents": saved})
    return rows


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[ACTIVE_MODE]["monthly"]
    rows = run(historical_windows(), allocations, frozen)
    top_six = {row["month"] for row in sorted(rows["current"], key=lambda row: row["return_pct"], reverse=True)[:6]}
    results = {}
    for key, monthly in rows.items():
        factors = [1+row["return_pct"]/100 for row in monthly]
        remaining = [1+row["return_pct"]/100 for row in monthly if row["month"] not in top_six]
        results[key] = {"windows": {period: score(monthly, *bounds) for period, bounds in WINDOWS.items()},
                        "worst_three_month_pct": 100*(min(prod(factors[i:i+3]) for i in range(len(factors)-2))-1),
                        "without_top_six_annualized_pct": 100*(prod(remaining)**(12/len(remaining))-1)}
        print(key, results[key], flush=True)
    save_report({"strategy": ACTIVE_MODE, "costs_bps": vars(STRESS), "top_six_baseline": sorted(top_six),
                 "scores": results, "monthly": {key: [{column: value for column, value in row.items()
                                                        if column != "hourly_factors"} for row in monthly]
                                               for key, monthly in rows.items()}}, REPORT)


if __name__ == "__main__":
    main()
