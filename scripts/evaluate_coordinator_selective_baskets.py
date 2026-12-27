"""Test strictly historical selection from a wider virtual trading universe."""

import json
from copy import copy
from itertools import combinations
from math import isclose, prod
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_failed_entries import score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_wide_baskets import WINDOWS
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_hybrid_baskets import BASKETS, historical_baskets
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-selective-baskets.json")
PAIR_CHOICES = tuple(combinations(range(1, len(BASKETS["9"])), 2))
SETTINGS = {f"{method}_{days}d": (method, days*24)
            for method in ("strength", "independence", "balanced", "residual_strength", "consistent")
            for days in (5, 10, 14)}


def choose_pairs(log_prices, first, settings):
    method, hours = settings
    if first < hours+1:
        return (0, 1, 2)
    changes = np.diff(log_prices[first-hours-1:first], axis=0)
    vol = np.maximum(changes.std(axis=0), 1e-12)
    strength = changes.sum(axis=0)/(vol*np.sqrt(hours))
    corr = np.corrcoef(changes.T)
    corr = np.nan_to_num(corr, nan=1.)
    residual = changes-changes[:, :1]*(corr[0]*vol/vol[0])
    relative = residual.sum(axis=0)/(np.maximum(residual.std(axis=0), 1e-12)*np.sqrt(hours))
    signs = np.sign(changes.reshape(-1, 24, changes.shape[1]).sum(axis=1)).mean(axis=0)

    def rank(pair):
        a, b = pair
        independence = 1-max(abs(corr[0, a]), abs(corr[0, b]), abs(corr[a, b]))
        momentum = (abs(strength[a])+abs(strength[b]))/2
        return {"strength": momentum, "independence": independence,
                "balanced": momentum*independence,
                "residual_strength": (abs(relative[a])+abs(relative[b]))/2,
                "consistent": (abs(signs[a])+abs(signs[b]))/2+.1*independence}[method]

    return (0, *max(PAIR_CHOICES, key=rank))


def select_columns(data, bands, gates, indices):
    market, closes, channels, btc = data
    market_view = copy(market)
    for field in ("opens", "marks", "high_marks", "funding", "funding_at_close", "adverse_receipts",
                  "daily_vol", "pressure"):
        setattr(market_view, field, getattr(market, field)[:, indices])
    market_view.trends = {hours: trend[:, indices] for hours, trend in market.trends.items()}
    channel_view = {hours: (high[:, indices], low[:, indices]) for hours, (high, low) in channels.items()}
    band_view = {hours: (high[:, indices], low[:, indices]) for hours, (high, low) in bands.items()}
    gate_view = tuple(gate if gate.shape[1] == 1 else gate[:, indices] for gate in gates)
    return (market_view, closes[:, indices], channel_view, btc), band_view, gate_view


def portfolio(data, bands, gates, frozen, first, last, allocation):
    market = data[0]
    trend, breakout = signals(data, frozen, bands, gates, first, last, allocation)
    gate = weekly_reversal_gate(market)[first-1:last-1]
    trend = keep_confirmed_entries(trend, gate, first, last)
    a, b = [settle(market, target, first, last) for target in (trend, breakout)]
    invested, weight = allocation["invested_share"], allocation["trend_weight"]
    equity = 1-invested+invested*(weight*np.array(a["equity_cents"])+(1-weight)*np.array(b["equity_cents"]))/BUDGET
    return {"month": allocation["month"], "return_pct": float(100*(equity[-1]-1)),
            "hourly_factors": equity.tolist(), "trades": a["trades"]+b["trades"]}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[ACTIVE_MODE]["monthly"]
    allocations = {row["month"]: row for row in published if row["month"] >= "2023-01"}
    rows = {name: [] for name in ("current", *SETTINGS)}
    for contracts, years in historical_baskets():
        pairs = BASKETS["9"]
        data = study_data({pair: contracts[pair] for pair in pairs})
        log_prices = np.log(data[1])
        bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data, breadth_pairs=3)
        views = {}
        for year, start, stop in years:
            for month, first, last in periods(data[0], year, start, stop):
                choices = {"current": (0, 1, 2), **{name: choose_pairs(log_prices, first, settings)
                                                    for name, settings in SETTINGS.items()}}
                outcomes = {}
                for name, indices in choices.items():
                    if indices not in views:
                        views[indices] = select_columns(data, bands, gates, indices)
                    if indices not in outcomes:
                        outcomes[indices] = portfolio(*views[indices], frozen, first, last, allocations[month])
                    outcome = outcomes[indices]
                    if name == "current" and not isclose(outcome["return_pct"], allocations[month]["return_pct"], abs_tol=1e-9):
                        raise ValueError(f"Published control differs in {month}")
                    rows[name].append({**outcome, "pairs": [pairs[i] for i in indices]})
    if len(rows["current"]) != len(allocations):
        raise ValueError("Comparison did not cover the expected calendar")
    top = {r["month"] for r in sorted(rows["current"], key=lambda r: r["return_pct"], reverse=True)[:6]}
    results = {}
    for name, monthly in rows.items():
        kept = [1+r["return_pct"]/100 for r in monthly if r["month"] not in top]
        results[name] = {"windows": {period: score(monthly, *bounds) for period, bounds in WINDOWS.items()},
                         "without_top_six_annualized_pct": 100*(prod(kept)**(12/len(kept))-1),
                         "monthly": [{key: value for key, value in r.items() if key != "hourly_factors"} for r in monthly]}
        print(name, [(key, round(s["annualized_pct"], 2), round(s["hourly_drawdown_pct"], 2))
                     for key, s in results[name]["windows"].items()], flush=True)
    best = max(SETTINGS, key=lambda key: results[key]["windows"]["early"]["annualized_pct"])
    save_report({"strategy": ACTIVE_MODE, "settings": SETTINGS, "top_six_baseline": sorted(top),
                 "selected_through_2024": best, "results": results}, REPORT)


if __name__ == "__main__":
    main()
