"""Reconcile historical virtual returns and losses by calendar year and source."""

import json
from functools import partial
from math import isclose
from pathlib import Path

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison
from scripts.evaluate_coordinator_context_neighbors import FILTER
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_slow_trend import BUDGET, STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import (
    ADAPTIVE_SHORT_MODE, RANGE_FILTER_MODE, BOTH_NEIGHBORS_MODE, BOTH_NEIGHBORS_FILTER,
    REPORT as PRIMARY_REPORT,
)


REPORT = Path(".local/coordinator-historical-attribution.json")
AMOUNTS = ("positive_trade_pp", "negative_trade_pp", "price_pp", "fees_pp", "spread_pp", "slippage_pp", "funding_pp")


def trade_costs(trade):
    quantity = trade["quantity"]
    side = trade["direction"]
    entry, exit_ = trade["entry_reference"], trade["exit_reference"]
    edge = float(STRESS.edge)
    fee = float(STRESS.fee_rate)
    fees = quantity*(entry*(1+side*edge)+exit_*(1-side*edge))*fee
    spread = quantity*(entry+exit_)*STRESS.spread_bps/20000
    slippage = quantity*(entry+exit_)*STRESS.slippage_bps/10000
    if not isclose(fees+spread+slippage, trade["cost_cents"], rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("Trade cost reconciliation failed")
    return fees, spread, slippage


def collect(captured, analogues, range_filter, data, trend, breakout, first, last):
    results = analogues.replays(data, trend, breakout, first, last, selected=(FILTER, BOTH_NEIGHBORS_FILTER))
    filtered = range_filter.replays(data, trend, breakout, first, last, selected=("both_veto",), fill_details=True)
    comparators = {BASE: results[BASE], "previous_neighbors": results[FILTER],
                   BOTH_NEIGHBORS_MODE: results[BOTH_NEIGHBORS_FILTER], RANGE_FILTER_MODE: filtered["both_veto"]}
    captured.append(comparators)
    return comparators


def month_attribution(legs, allocation):
    result = {key: 0. for key in AMOUNTS}
    result.update(trades=0, losing_trades=0, losses_with_wrong_direction=0, losses_with_correct_direction=0)
    weights = (allocation["trend_weight"], 1-allocation["trend_weight"])
    for replay, weight in zip(legs, weights, strict=True):
        factor = 100*weight*allocation["invested_share"]/BUDGET
        for trade in replay["trade_log"]:
            fees, spread, slippage = trade_costs(trade)
            net = trade["net_cents"]
            result["trades"] += 1
            result["positive_trade_pp"] += factor*max(net, 0.)
            result["negative_trade_pp"] += factor*max(-net, 0.)
            result["price_pp"] += factor*trade["price_pnl_cents"]
            result["fees_pp"] += factor*fees
            result["spread_pp"] += factor*spread
            result["slippage_pp"] += factor*slippage
            result["funding_pp"] += factor*trade["funding_cents"]
            if net < 0:
                result["losing_trades"] += 1
                key = "losses_with_correct_direction" if trade["price_pnl_cents"] > 0 else "losses_with_wrong_direction"
                result[key] += 1
    return result


def period_attribution(rows, monthly):
    capital = 1.
    totals = {key: 0. for key in AMOUNTS}
    for row, attribution in zip(rows, monthly, strict=True):
        for key in AMOUNTS:
            totals[key] += capital*attribution[key]
        capital *= 1+row["return_pct"]/100
    annual_return = 100*(capital-1)
    net = totals["positive_trade_pp"]-totals["negative_trade_pp"]
    net_sources = totals["price_pp"]-totals["fees_pp"]-totals["spread_pp"]-totals["slippage_pp"]+totals["funding_pp"]
    if not (isclose(net, annual_return, abs_tol=1e-8) and isclose(net_sources, annual_return, abs_tol=1e-8)):
        raise ValueError("Period return reconciliation failed")
    counts = {key: sum(row[key] for row in monthly) for key in ("trades", "losing_trades", "losses_with_wrong_direction", "losses_with_correct_direction")}
    return {**summary(rows, factor_field="hourly_factors"), **totals, **counts}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    allocations = published[ADAPTIVE_SHORT_MODE]["monthly"]
    captured = []
    analogues = Comparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20))
    rows = evaluate(historical_windows(), allocations, frozen, historical=True,
                    band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                    exit_candidates=partial(collect, captured, analogues, RangeComparison()))
    results = {}
    for mode, series in rows.items():
        monthly = [month_attribution(legs[mode], allocation) for legs, allocation in zip(captured, allocations, strict=True)]
        for row, details in zip(series, monthly, strict=True):
            details["month"] = row["month"]
            if not isclose(details["positive_trade_pp"]-details["negative_trade_pp"], row["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Monthly reconciliation failed: {mode} {row['month']}")
        years = sorted({row["month"][:4] for row in series})
        results[mode] = {"full": period_attribution(series, monthly), "years": {
            year: period_attribution([r for r in series if r["month"].startswith(year)],
                                     [r for r in monthly if r["month"].startswith(year)]) for year in years},
            "monthly": monthly}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "units": "percentage points of opening capital for each period; published simulation execution costs",
                 "results": results}, REPORT)
    for mode, result in results.items():
        full = result["full"]
        print(mode, {key: round(full[key], 2) for key in ("compounded_pct", "positive_trade_pp", "negative_trade_pp", "price_pp", "fees_pp", "spread_pp", "slippage_pp", "funding_pp")}, flush=True)


if __name__ == "__main__":
    main()
