"""Compound virtual trades with causal optional minute entries."""

import json
from itertools import product
from math import isclose
from pathlib import Path

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_slow_trend import BUDGET, PAIRS
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


ROOT = Path(".local")
REPORT = ROOT / "coordinator-optional-minutes-portfolio.json"
RULES = {f"{observe}m_{enter}m_{threshold}bp": (observe, enter, threshold)
         for (observe, enter), threshold in product(((1, 5), (5, 15), (15, 60)), (0, 5, 10))}


def compound(trades, quotes, rule):
    original = [BUDGET/len(PAIRS)]*len(PAIRS)
    revised = original.copy()
    entered = 0
    for trade in trades:
        pair, direction = trade["pair_index"], trade["direction"]
        gross = trade["net_cents"]
        if rule is None:
            revised[pair] += gross
            entered += 1
        else:
            observe, enter, threshold = rule
            key = trade["entry_utc"], PAIRS[pair], "buy" if direction > 0 else "sell"
            delta = quotes[key]
            if delta[str(observe)] >= threshold and trade["entry_utc"]+60*enter < trade["exit_utc"]:
                entry_cost = trade["entry_reference"]*trade["quantity"]
                edge = float(STRESS.edge)
                price_change = entry_cost*(1+direction*edge)*delta[str(enter)]/10_000
                revised[pair] *= 1+(gross+price_change)/original[pair]
                entered += 1
        original[pair] += gross
    return sum(revised)-BUDGET, entered


def main():
    published = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    quotes = {(r["utc"], r["asset"], r["side"]): r["advantage_bps"]
              for r in json.loads((ROOT/"coordinator-entry-minutes-binance.json").read_bytes())["entries"]}
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    rows = {key: [] for key in ("current", *RULES)}
    previous_market = None
    for (data, _, month, first, last), allocation in zip(historical_windows(), published, strict=True):
        if month != allocation["month"]:
            raise ValueError(f"Unmatched month {month}")
        market = data[0]
        if market is not previous_market:
            bands = exit_bands(data, build_bands(data)["short_exit_90h"], SETTINGS["adaptive_slow"])
            gates, btc = prepare_gates(data), weekly_reversal_gate(market)
            previous_market = market
        trend, breakout = signals(data, frozen, bands, gates, first, last, allocation)
        trend = keep_confirmed_entries(trend, btc[first-1:last-1], first, last)
        legs = [settle(market, signal, first, last, fill_details=True)["trade_log"] for signal in (trend, breakout)]
        weight, invested = allocation["trend_weight"], allocation["invested_share"]
        for key in rows:
            a, b = [compound(trades, quotes, RULES.get(key)) for trades in legs]
            result = 100*invested*(weight*a[0]+(1-weight)*b[0])/BUDGET
            if key == "current" and not isclose(result, allocation["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Unreconciled published return in {month}")
            rows[key].append({"month": month, "return_pct": result, "trades": a[1]+b[1]})
    scores = {key: {"full": diagnostics(months),
                    "early": diagnostics([r for r in months if r["month"] < "2025-01"]),
                    "later": diagnostics([r for r in months if r["month"] >= "2025-01"])}
              for key, months in rows.items()}
    for key, periods in scores.items():
        print(key, [(period, round(s["annualized_pct"], 2), s["negative"], s["trades"])
                    for period, s in periods.items()])
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "rules": RULES, "scores": scores, "monthly": rows,
                 "funding_treatment": "Original trade funding retained for accepted entries"}, REPORT)


if __name__ == "__main__":
    main()
