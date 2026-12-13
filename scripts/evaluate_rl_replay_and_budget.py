"""Repeat a day with its learned Q-table and isolate position sizing on fixed fills."""

import argparse
from collections import defaultdict
from datetime import date
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from lab.main import create_app
from lab.market_day import DayStart, load_day, market_votes, step_day
from lab.research_data import returns_correlation
from scripts.evaluate_day_exits import PAIRS
from scripts.evaluate_day_rl import replay
from scripts.evaluate_rl_entries import DAYS


VARIANTS = ("original", "equal_20", "correlation_cap")


def fixed_orders(setup, candles, fills, variant):
    """Keep the original order times and pairs while changing only buy limits."""
    schedule = defaultdict(list)
    for fill in fills:
        keys = ("side", "pair", "decision_at", "reason", "limit")
        schedule[fill["decision_at"]].append({key: fill[key] for key in keys if key in fill})

    budget = setup["budget"]
    state = {"cash": budget, "positions": {}, "orders": [], "equity": budget, "fees": 0}
    skip_votes = {pair: {"vote": "skip"} for pair in candles}
    pair_index = {pair: column for column, pair in enumerate(candles)}
    closes = np.array([[bar["close"] for bar in candles[pair]] for pair in candles]).T
    peak, drawdown = budget, 0
    capped_entries = 0
    for cursor in range(setup["count"]):
        state, event = step_day({"setup": setup, "candles": candles, "cursor": cursor, "state": state},
                                observed_votes=skip_votes)
        peak = max(peak, state["equity"])
        drawdown = max(drawdown, (peak - state["equity"]) / peak)
        orders = [order.copy() for order in schedule[event["at"]]]
        if variant != "original":
            exposed = set(state["positions"]) - {order["pair"] for order in orders if order["side"] == "sell"}
            end = setup["warmup"] + cursor + 1
            correlation = returns_correlation(closes[end - 25:end]) if variant == "correlation_cap" else None
            buys = []
            for order in orders:
                if order["side"] != "buy":
                    continue
                pair = order["pair"]
                cap = correlation is not None and any(
                    correlation[pair_index[pair], pair_index[peer]] >= .75 for peer in exposed
                )
                capped_entries += int(cap)
                order["limit"] = state["equity"] * (10 if cap else 20) // 100
                buys.append(order)
                exposed.add(pair)
            requested = sum(order["limit"] for order in buys)
            if requested > state["cash"]:
                for order in buys:
                    order["limit"] = order["limit"] * state["cash"] // requested
            if any(order["limit"] < 2 for order in buys):
                raise ValueError(f"{variant}: insufficient cash for a comparable buy at {event['at']}.")
        state["orders"] = orders

    def identities(rows):
        return [(fill["side"], fill["pair"], fill["at"]) for fill in rows]

    if identities(state["fills"]) != identities(fills) or state["positions"] or state["orders"]:
        raise ValueError(f"{variant}: the sizing policy could not reproduce every scheduled fill.")
    return {
        "net_cents": state["equity"] - budget,
        "fees_cents": state["fees"],
        "friction_cents": state.get("friction", 0),
        "buy_turnover_cents": sum(fill["amount"] + fill["fee"] for fill in state["fills"] if fill["side"] == "buy"),
        "drawdown_pct": 100 * drawdown,
        "capped_entries": capped_entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+", type=date.fromisoformat, default=DAYS)
    args = parser.parse_args()
    days = sorted(set(args.days))
    repeat_results = defaultdict(list)
    sizing_results = defaultdict(list)
    with TestClient(create_app(Path(".local/research/market-cache.sqlite3"), serve_ui=False)) as client:
        for day in days:
            config = DayStart(day=day, budget=250_000, pairs=PAIRS, spread_bps=4, slippage_bps=3, request_id=uuid4())
            setup, candles = load_day(client.app.state.market, config)
            if setup["pairs"] != PAIRS:
                raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
            warmup = setup["warmup"]
            votes = [
                {pair: market_votes(bars[:warmup + cursor + 1], setup["interval"]) for pair, bars in candles.items()}
                for cursor in range(setup["count"])
            ]
            first, first_metrics = replay(setup, candles, votes, "rl")
            checkpoint = first["rl"]
            second, second_metrics = replay(setup, candles, votes, "rl", checkpoint)
            frozen, frozen_metrics = replay(setup, candles, votes, "rl_frozen", checkpoint)
            assert checkpoint["updates"] == setup["count"] - 1
            assert second["rl"]["updates"] == 2 * checkpoint["updates"]
            assert frozen["rl"]["q"] == checkpoint["q"] and frozen["rl"]["day_updates"] == 0
            repeat = {"first": first_metrics, "second": second_metrics, "same_day_frozen": frozen_metrics}
            print(day, "repeat", repeat, "q_changed", second["rl"]["q"] != checkpoint["q"], flush=True)
            for mode, metrics in repeat.items():
                repeat_results[mode].append(metrics)
            for policy, source in (("rl", first), ("ensemble", replay(setup, candles, votes, "ensemble")[0])):
                for variant in VARIANTS:
                    summary = fixed_orders(setup, candles, source["fills"], variant)
                    if variant == "original":
                        assert summary["net_cents"] == source["equity"] - setup["budget"]
                    sizing_results[policy, variant].append(summary)
                    print(day, policy, variant, summary, flush=True)
    for policy, rows in repeat_results.items():
        print("repeat total", policy, "net_cents", sum(row["net_cents"] for row in rows),
              "trades", sum(row["trades"] for row in rows),
              "days_better_than_first", sum(row["net_cents"] > first["net_cents"]
                                           for row, first in zip(rows, repeat_results["first"], strict=True)))
    for (policy, variant), rows in sizing_results.items():
        totals = {key: sum(row[key] for row in rows) for key in rows[0] if key != "drawdown_pct"}
        totals["max_day_drawdown_pct"] = max(row["drawdown_pct"] for row in rows)
        turnover = totals["buy_turnover_cents"]
        totals["net_bps_on_buy_turnover"] = 10_000 * totals["net_cents"] / turnover if turnover else None
        print("sizing total", policy, variant, totals)


if __name__ == "__main__":
    main()
