"""Audit simultaneous fill netting and causal confirmation of the coordinator's entries."""

import json
from functools import partial
from itertools import product
from math import fsum, isclose
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule, settle_fills
from scripts.evaluate_coordinator_regime_defense import simulated
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_year import YEAR
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-forecast-execution.json")
BASE = "current"
RULES = {
    f"{leg}_{method}_{hours}h": (leg, method, hours)
    for leg, method, hours in product(("trend", "breakout", "both"),
                                      ("coin_and_btc", "conflict", "pressure", "strong_pressure", "stretch"), (6, 12))
}
PRESSURE_LIMITS = {"pressure": -.12, "strong_pressure": -.25, "stretch": -.05}
FRESH_SEEDS = tuple(range(861901, 861906))


def confirm_entries(targets, other, market, first, last, method, hours):
    """Wait for a new close only when an original entry shows conflicting evidence."""
    start, stop = first-1, last-1
    result = targets.copy()
    fast = market.trends[12]
    for pair, active in enumerate(targets[start:stop].T):
        boundaries = np.r_[0, np.flatnonzero(active[1:] != active[:-1])+1, len(active)] + start
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            direction = targets[left, pair]
            if direction == 0:
                continue
            coin = direction*fast[left, pair]
            market_move = direction*fast[left, 0]
            pressure_limit = PRESSURE_LIMITS.get(method)
            if pressure_limit is not None:
                uncertain = direction*market.pressure[left, pair] < pressure_limit
                if method == "stretch":
                    uncertain &= direction*market.trends[6][left, pair] > .95
            elif method == "coin_and_btc":
                uncertain = coin < 0 and market_move < 0
            else:
                uncertain = direction*other[left, pair] < 0 and coin < .25
            if not uncertain:
                continue
            check = slice(left+1, min(right, left+hours+1))
            if pressure_limit is None:
                acceptable = (direction*fast[check, pair] > 0) & (direction*fast[check, 0] > -.25)
            else:
                acceptable = (direction*market.pressure[check, pair] > 0) & (direction*fast[check, pair] > 0)
            confirmed = np.flatnonzero(acceptable)
            entry = left+1+confirmed[0] if confirmed.size else right
            result[left:entry, pair] = 0
    return result


def monthly_stats(legs, month):
    totals = settle_fills(legs, STRESS)
    cost_saved = totals["gross_cost_cents"]-totals["net_cost_cents"]
    baseline = fsum(share*result["return_pct"] for share, result in legs)
    price_moves = [(share, fill["price_pnl_cents"]) for share, result in legs for fill in result["trade_log"]]
    return {"month": month, "baseline_pct": baseline, "return_pct": baseline+100*cost_saved/BUDGET,
            "trades": len(price_moves), "wrong_way": sum(move < 0 for _, move in price_moves),
            "price_pnl_cents": fsum(share*move for share, move in price_moves),
            "wrong_price_pnl_cents": fsum(-share*move for share, move in price_moves if move < 0), **totals}


def compare(windows, allocations, frozen, *, historical=True, selected=RULES):
    monthly = {key: [] for key in (BASE, *selected)}
    previous_market = None
    for (data, _, month, first, last), allocation in zip(windows, allocations, strict=True):
        if month != allocation["month"]:
            raise ValueError(f"Allocation mismatch in {month}")
        market = data[0]
        if market is not previous_market:
            bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data)
            btc_gate = weekly_reversal_gate(market)
            previous_market = market
        trend, breakout = signals(data, frozen, bands, gates, first, last, allocation)
        trend = keep_confirmed_entries(trend, btc_gate[first-1:last-1], first, last)
        weight, invested = allocation["trend_weight"], allocation["invested_share"]
        replay_cache = {}

        def replay(targets):
            key = targets[first-1:last-1].tobytes()
            if key not in replay_cache:
                replay_cache[key] = settle(market, targets, first, last, fill_details=True)
            return replay_cache[key]

        def record(trend_plan, break_plan):
            return monthly_stats(((invested*weight, replay(trend_plan)),
                                  (invested*(1-weight), replay(break_plan))), month)

        baseline = record(trend, breakout)
        if historical and not isclose(baseline["baseline_pct"], allocation["return_pct"], abs_tol=1e-9):
            raise ValueError(f"Published baseline does not reconcile in {month}")
        monthly[BASE].append(baseline)
        for key in selected:
            leg, method, hours = RULES[key]
            trend_plan, breakout_plan = trend, breakout
            if leg in ("trend", "both"):
                trend_plan = confirm_entries(trend, breakout, market, first, last, method, hours)
            if leg in ("breakout", "both"):
                breakout_plan = confirm_entries(breakout, trend, market, first, last, method, hours)
            monthly[key].append(record(trend_plan, breakout_plan))
    return monthly


def summarize(series, first, last):
    rows = [row for row in series if first <= row["month"] <= last]
    fields = ("wrong_way", "trades", "price_pnl_cents", "wrong_price_pnl_cents", "gross_cost_cents", "net_cost_cents",
              "gross_turnover_cents", "net_turnover_cents", "offset_groups", "forced_exits")
    totals = {field: fsum(row[field] for row in rows) for field in fields}
    totals["wrong_way_pct"] = 100*totals["wrong_way"]/totals["trades"]
    return {"netted": diagnostics(rows), "unnetted": diagnostics([{**row, "return_pct": row["baseline_pct"]}
                                                                for row in rows]), **totals}


def qualifies(candidate, control):
    return (candidate["wrong_way_pct"] < control["wrong_way_pct"]
            and candidate["wrong_price_pnl_cents"] < control["wrong_price_pnl_cents"]
            and candidate["unnetted"]["annualized_pct"] >= control["unnetted"]["annualized_pct"])


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    monthly = compare(historical_windows(), published[ACTIVE_MODE]["monthly"], frozen)
    scores = {key: {period: summarize(rows, *bounds) for period, bounds in WINDOWS.items()}
              for key, rows in monthly.items()}
    baseline = scores[BASE]
    selected = [key for key, scores_by_period in scores.items() if key != BASE
                and qualifies(scores_by_period["development"], baseline["development"])]
    passed = [key for key in selected if qualifies(scores[key]["later"], baseline["later"])
              and scores[key]["later"]["net_cost_cents"] <= baseline["later"]["net_cost_cents"]]
    distinct = []
    for key in passed:
        if not any(monthly[key] == monthly[other] for other in distinct):
            distinct.append(key)
    synthetic = simulated(frozen, FRESH_SEEDS, evaluator=partial(compare, historical=False, selected=distinct),
                          summarize_rows=partial(summarize, first=f"{YEAR}-01", last=f"{YEAR}-12"))
    for key in (BASE, *distinct):
        results = [year["scores"][key] for year in synthetic]
        print("Synthetic", key, "median return", round(median(r["netted"]["compounded_pct"] for r in results), 3),
              "wrong-way %", round(100*fsum(r["wrong_way"] for r in results)/fsum(r["trades"] for r in results), 3))
    save_report({"strategy": ACTIVE_MODE, "costs_bps": vars(STRESS), "windows": WINDOWS,
                 "development_pass": selected, "later_pass": passed, "scores": scores, "monthly": monthly,
                 "synthetic_runs": synthetic,
                 "netting_method": "Fixed virtual fills, same coin, timestamp, and opening quote; forced exits separate"},
                REPORT)
    print("Selected:", selected, "Confirmed:", passed)
    for key in (BASE, *selected):
        for period in ("full", "later"):
            result = scores[key][period]
            print(key, period, "wrong%", round(result["wrong_way_pct"], 3),
                  "year%", [round(result[name]["annualized_pct"], 3) for name in ("unnetted", "netted")])


if __name__ == "__main__":
    main()
