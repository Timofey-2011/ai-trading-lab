"""Attribute historical losses of the primary virtual coordinator."""

import json
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.audit_adaptive_returns import load_baskets
from scripts.evaluate_adaptive_entries import HOUR, fetch, periods, timestamp
from scripts.evaluate_bounded_coordinator import BASE_REPORT, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, align, simulate
from scripts.evaluate_breakout_confirmation import FULL_2023, HISTORY, MID
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, replay
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-loss-audit.json")


def replay_archives():
    return (
        (fetch(HISTORY, first=timestamp("2020-09-16"), end=timestamp("2023-01-01"), allow_estimate=True)["pairs"],
         [(2020, 10, 12), (2021, 1, 12), (2022, 1, 12)]),
        (fetch(FULL_2023, first=timestamp("2022-12-15"), end=timestamp("2024-01-01"), allow_estimate=True)["pairs"],
         [(2023, 1, 12)]),
        (fetch(MID, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"), allow_estimate=True)["pairs"],
         [(2024, 1, 12)]),
        (load_baskets()[0], [(2025, 1, 12), (2026, 1, 11)]),
    )


def audits(rule):
    for contracts, years in replay_archives():
        data = study_data(contracts)
        market, closes, _, _ = data
        btc = list(contracts).index("BTCUSDT")
        for year, first_month, last_month in years:
            months = periods(market, year, first_month=first_month, last_month=last_month)
            trend = replay(market, months, FUTURES, rule, details=True, margin_share=1)
            channel = breakout(data, months, Breakout(336, 24, True, .025), FUTURES,
                               margin_share=1, trade_details=True)["series"]
            for (month, first, last), a, b in zip(months, trend, channel, strict=True):
                # Sample the 00:00 UTC opens over the exact simulation interval.
                log_prices = np.log(market.opens[first:last+1:24, btc])
                moves = np.diff(log_prices)
                distance = abs(moves).sum()
                yield month, a, b, {
                    "btc_pct": float(100*np.expm1(moves.sum())),
                    "btc_path_efficiency": float(abs(moves.sum())/distance) if distance else 0,
                }


def contributions(leg, weight):
    trades = leg["trade_log"]
    factor = 100*weight/BUDGET
    amounts = {name: factor*sum(t[key] for t in trades) for name, key in (
        ("price_pp", "price_pnl_cents"), ("cost_pp", "cost_cents"), ("funding_pp", "funding_cents"),
        ("net_pp", "net_cents"))}
    if not isclose(amounts["net_pp"], weight*leg["return_pct"], abs_tol=1e-10):
        raise ValueError(f"Unreconciled trade log for {leg['month']}")
    return {**amounts, "trades": len(trades), "net_losing_trades": sum(t["net_cents"] < 0 for t in trades),
            "adverse_price_trades": sum(t["price_pnl_cents"] < 0 for t in trades),
            "long_net_pp": factor*sum(t["net_cents"] for t in trades if t["direction"] > 0),
            "short_net_pp": factor*sum(t["net_cents"] for t in trades if t["direction"] < 0)}


def group(rows):
    return {"months": len(rows), "negative": sum(r["return_pct"] < 0 for r in rows),
            "mean_pct": mean(r["return_pct"] for r in rows)}


def main():
    base = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    normal, stressed = align(base, "normal"), align(base, "stress")
    primary = simulate(normal, stressed, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)
    stress_primary = simulate(stressed, stressed, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)
    equal = simulate(normal, stressed, 1, fixed=.5)
    rows = []
    for (month, a, b, market), p, s, e in zip(audits(rule), primary, stress_primary, equal, strict=True):
        weight = p["trend_weight"]
        trend, channel = contributions(a, weight), contributions(b, 1-weight)
        if month != p["month"] or not isclose(trend["net_pp"]+channel["net_pp"], p["return_pct"], abs_tol=1e-10):
            raise ValueError(f"Replay differs from reference for {month}")
        hindsight = max(.4*a["return_pct"]+.6*b["return_pct"], .6*a["return_pct"]+.4*b["return_pct"])
        rows.append({**p, **market, "stress_pct": s["return_pct"], "equal_pct": e["return_pct"],
                     "best_allowed_mix_pct": hindsight, "trend": trend, "breakout": channel,
                     **{k: trend[k]+channel[k] for k in ("price_pp", "cost_pp", "funding_pp")}})
    losses = [r for r in rows if r["return_pct"] < 0]
    ordered = sorted(rows, key=lambda r: r["btc_path_efficiency"])
    third = len(ordered)//3
    cuts = {"low": ordered[:third], "middle": ordered[third:-third], "high": ordered[-third:]}
    report = {
        "all": group(rows),
        "market_regimes": {k: group(v) for k, v in cuts.items()},
        "btc_direction": {k: group([r for r in rows if (r["btc_pct"] > 0) == up])
                          for k, up in (("up", True), ("down_or_flat", False))},
        "loss_breakdown": {
            "both_negative": sum(r["trend"]["net_pp"] < 0 and r["breakout"]["net_pp"] < 0 for r in losses),
            "trend_only_negative": sum(r["trend"]["net_pp"] < 0 <= r["breakout"]["net_pp"] for r in losses),
            "breakout_only_negative": sum(r["breakout"]["net_pp"] < 0 <= r["trend"]["net_pp"] for r in losses),
            "negative_with_any_allowed_mix": sum(r["best_allowed_mix_pct"] < 0 for r in losses),
            "negative_with_fixed_equal": sum(r["equal_pct"] < 0 for r in losses),
            "worse_than_fixed_equal": sum(r["return_pct"] < r["equal_pct"]-1e-10 for r in losses),
            "gross_price_negative": sum(r["price_pp"] < 0 for r in losses),
            "before_execution_costs_nonnegative": sum(r["return_pct"]+r["cost_pp"] >= 0 for r in losses),
            "stress_negative_months": sum(r["stress_pct"] < 0 for r in rows),
        },
        "monthly": rows,
    }
    save_report(report, REPORT)
    print(json.dumps({key: value for key, value in report.items() if key != "monthly"}, indent=2))


if __name__ == "__main__":
    main()
