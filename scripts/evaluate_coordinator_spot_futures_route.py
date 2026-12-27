"""Replay the published coordinator with alternative virtual execution venues."""

import argparse
import json
from dataclasses import replace
from math import isclose
from pathlib import Path

import numpy as np

from lab.carry_research import PERPETUAL, SPOT, STRESS_PERPETUAL, STRESS_SPOT
from lab.execution import ExecutionCosts
from lab.intraday_evolution import SpotExecution, replay_month
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_slow_trend import BUDGET, DATA, PAIRS
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-spot-futures-route.json")
VALIDATION_REPORT = Path(".local/coordinator-spot-futures-route-validation.json")
COST_CASES = {"equal": (STRESS, STRESS), "normal_by_venue": (PERPETUAL, SPOT),
              "stress_by_venue": (STRESS_PERPETUAL, STRESS_SPOT),
              "wide_spot": (STRESS_PERPETUAL, ExecutionCosts(15, 12, 9))}
ARCHIVES = (Path(".local/spot-hourly-2023-01-01.json"), Path(".local/spot-hourly-2023-04-01.json"), DATA)
PERIODS = {"2023_partial": ("2023-01", "2023-12"), "2025": ("2025-01", "2025-12"),
           "2026_partial": ("2026-01", "2026-11"), "recent": ("2025-01", "2026-11")}


def load_spot():
    candles = {pair: {} for pair in PAIRS}
    for path in ARCHIVES:
        archive = json.loads(path.read_text(encoding="utf-8"))
        if archive["source"] != "binance-spot" or tuple(archive["candles"]) != PAIRS:
            raise ValueError(f"Unexpected spot candle source or pair list in {path}")
        for pair, bars in archive["candles"].items():
            for bar in bars:
                if not bar["closed"] or bar["close_time"] != bar["time"]+3600:
                    raise ValueError(f"Unclosed spot candle in {path}")
                quote = bar["open"], bar["close"]
                if candles[pair].setdefault(bar["time"], quote) != quote:
                    raise ValueError(f"Conflicting candle in {path} at {bar['time']}")
    return candles


def align_spot(times, candles, costs=None):
    quotes = np.array([[candles[pair].get(int(time), (np.nan, np.nan)) for pair in PAIRS] for time in times])
    complete = np.isfinite(quotes).all(axis=(1, 2)) & (quotes > 0).all(axis=(1, 2))
    return SpotExecution(times, quotes[:, :, 0], quotes[:, :, 1], costs), complete


def run(windows, allocations, frozen, candles, *, futures_costs=STRESS, spot_costs=None, reconcile=True,
        route_decisions=None):
    variants = {"futures_only": [], "half_spot_longs": [], "spot_longs": []}
    skipped = []
    previous_market = None
    for (data, _, month, first, last), allocation in zip(windows, allocations, strict=True):
        if month != allocation["month"]:
            raise ValueError(f"Unmatched month {month}")
        market = data[0]
        if market is not previous_market:
            bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data)
            btc_gate = weekly_reversal_gate(market)
            spot, complete = align_spot(market.times, candles, spot_costs)
            if route_decisions is not None:
                spot = replace(spot, entry_allowed=route_decisions(data, spot, futures_costs))
            previous_market = market
        if not complete[first:last+1].all():
            skipped.append(month)
            continue
        trend, breakout = signals(data, frozen, bands, gates, first, last, allocation)
        trend = keep_confirmed_entries(trend, btc_gate[first-1:last-1], first, last)
        share, invested = allocation["trend_weight"], allocation["invested_share"]

        def replay(plan, route):
            return replay_month(market, plan, first, last, 1, futures_costs, BUDGET, margin_share=1, vol_target=.025,
                                forced_close=True, details=True, include_equity=True, spot_longs=route)

        def portfolio(route):
            legs = ((share, replay(trend, route)), (1-share, replay(breakout, route)))
            equity = (1-invested) + invested*sum(weight*np.array(row["equity_cents"])/BUDGET
                                                 for weight, row in legs)
            return {"hourly_factors": equity.tolist(), "return_pct": float(100*(equity[-1]-1)),
                    "trades": sum(row["trades"] for _, row in legs),
                    "cost_cents": invested*sum(weight*(row["fees_cents"]+row["friction_cents"]) for weight, row in legs),
                    "funding_cents": invested*sum(weight*row["funding_cents"] for weight, row in legs),
                    "forced_exits": sum(len(row["forced_closes"]) for _, row in legs)}

        control, mixed = portfolio(None), portfolio(spot)
        if reconcile and not isclose(control["return_pct"], allocation["return_pct"], abs_tol=1e-9):
            raise ValueError(f"Published control differs in {month}")
        half = {field: (control[field]+mixed[field])/2 for field in ("return_pct", "cost_cents", "funding_cents")}
        half["hourly_factors"] = ((np.asarray(control["hourly_factors"])+mixed["hourly_factors"])/2).tolist()
        half["trades"] = control["trades"]
        half["forced_exits"] = max(control["forced_exits"], mixed["forced_exits"])
        for key, row in zip(variants, (control, half, mixed), strict=True):
            variants[key].append({"month": month, **row})
    return variants, skipped


def summarize(monthly):
    scores = {}
    for policy, rows in monthly.items():
        scores[policy] = {}
        for period, (first, last) in PERIODS.items():
            sample = [row for row in rows if first <= row["month"] <= last]
            if not sample:
                continue
            scores[policy][period] = {**score(sample, first, last), "calendar": [row["month"] for row in sample],
                                      "cost_cents": sum(row["cost_cents"] for row in sample),
                                      "funding_cents": sum(row["funding_cents"] for row in sample),
                                      "forced_exits": sum(row["forced_exits"] for row in sample)}
            result = scores[policy][period]
    return scores


def compact(monthly):
    return {key: [{column: value for column, value in row.items() if column != "hourly_factors"}
                  for row in rows] for key, rows in monthly.items()}


def validate(windows, allocations, frozen, candles):
    cases = {}
    for label, (future, spot) in COST_CASES.items():
        monthly, skipped = run(windows, allocations, frozen, candles, futures_costs=future,
                               spot_costs=spot, reconcile=label == "equal")
        scores = summarize(monthly)
        cases[label] = {"futures_bps": vars(future), "spot_bps": vars(spot), "scores": scores,
                        "monthly": compact(monthly), "skipped_months": skipped}
        for policy in ("futures_only", "spot_longs"):
            print(label, policy, [(period, round(result["compounded_pct"], 3), round(result["hourly_drawdown_pct"], 3),
                                   result["negative"]) for period, result in scores[policy].items()], flush=True)
    passing = [label for label, case in cases.items() if all(
        case["scores"]["spot_longs"][period]["compounded_pct"] >= base["compounded_pct"]
        and case["scores"]["spot_longs"][period]["hourly_drawdown_pct"] <= base["hourly_drawdown_pct"]
        for period, base in case["scores"]["futures_only"].items())]
    return {"strategy": ACTIVE_MODE, "archives": [str(path) for path in ARCHIVES],
            "periods": PERIODS, "passing_cases": passing, "passed_all_cases": len(passing) == len(cases), "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Repeat the comparison with different venue costs.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    allocations = published[ACTIVE_MODE]["monthly"]
    candles = load_spot()
    if args.validate:
        save_report(validate(list(historical_windows()), allocations, frozen, candles), VALIDATION_REPORT)
        return
    monthly, skipped = run(historical_windows(), allocations, frozen, candles)
    scores = summarize(monthly)
    for policy, periods in scores.items():
        for period, result in periods.items():
            print(policy, period, result["months"], round(result["compounded_pct"], 3),
                  round(result["hourly_drawdown_pct"], 3), result["negative"])
    save_report({"strategy": ACTIVE_MODE, "archives": [str(path) for path in ARCHIVES],
                 "execution_costs_bps_both_venues": vars(STRESS), "periods": PERIODS,
                 "monthly": compact(monthly),
                 "skipped_months": skipped, "scores": scores}, REPORT)


if __name__ == "__main__":
    main()
