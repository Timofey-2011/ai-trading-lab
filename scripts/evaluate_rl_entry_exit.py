"""Select causal entry and exit rules on validation days, then replay fresh days."""

from datetime import date
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from lab.day_exit_rules import exit_reason
from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.market_day import DayStart, load_day, market_votes, step_day
from scripts.evaluate_day_exits import PAIRS
from scripts.evaluate_day_rl import replay


VALIDATION = tuple(date(2025, 5, day) for day in (3, 7, 11, 15, 21, 27))
TEST = tuple(date(2025, 6, day) for day in (3, 7, 11, 15, 19, 23, 27, 30))
GATES = ("all", "trend", "range", "trend_range")
EXITS = ((6, None), (3, None), (12, None), (24, None), (12, "profit_or_cut"), (12, "trail"))


def load(market, dates):
    for day in dates:
        setup, candles = load_day(market, DayStart(day=day, budget=250_000, pairs=PAIRS, spread_bps=4,
                                                   slippage_bps=3, request_id=uuid4()))
        if setup["pairs"] != PAIRS:
            raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
        warmup = setup["warmup"]
        votes = [{pair: market_votes(bars[:warmup + cursor + 1], setup["interval"]) for pair, bars in candles.items()}
                 for cursor in range(setup["count"])]
        state, _ = replay(setup, candles, votes, "rl")
        candidates = {}
        factor = ExecutionCosts.from_setup(setup).return_factor()
        for fill in state["fills"]:
            cursor = (fill["decision_at"] - setup["start"]) // 300 - 1
            if fill["side"] != "buy" or cursor + 1 + max(horizon for horizon, _ in EXITS) >= setup["count"]:
                continue
            pair = fill["pair"]
            rows = candles[pair][:warmup + cursor + 1]
            trending = rows[-1]["close"] > rows[-13]["close"]
            recent = rows[-12:]
            price_range = (max(bar["high"] for bar in recent) - min(bar["low"] for bar in recent)) / rows[-1]["close"]
            enough_range = price_range >= 3 * (1 - factor)
            candidates[cursor, pair] = {"all": True, "trend": trending, "range": enough_range,
                                        "trend_range": trending and enough_range}
        print("snapshot", day, "candidates", len(candidates), flush=True)
        yield setup, candles, candidates


def performance(day, gate, exit_):
    setup, candles, candidates = day
    horizon, adaptive = exit_
    setup = {**setup, "horizon": horizon}
    state = {"cash": setup["budget"], "positions": {}, "orders": [], "equity": setup["budget"], "fees": 0}
    peak, drawdown = setup["budget"], 0
    for cursor in range(setup["count"]):
        votes = {pair: {"vote": "up" if candidates.get((cursor, pair), {}).get(gate) else "skip",
                        "up": 3, "down": 0, "strength": 0} for pair in candles}
        state, _ = step_day({"setup": setup, "candles": candles, "cursor": cursor, "state": state},
                            observed_votes=votes, portfolio_exit=adaptive)
        peak = max(peak, state["equity"])
        drawdown = max(drawdown, 100 * (peak - state["equity"]) / peak)
    buys = [fill for fill in state["fills"] if fill["side"] == "buy"]
    assert not state["positions"] and not state["orders"]
    return state["equity"] - setup["budget"], drawdown, buys


def paired(day, buys, exit_):
    setup, candles, _ = day
    horizon, rule = exit_
    factor = ExecutionCosts.from_setup(setup).return_factor()
    for buy in buys:
        bars = candles[buy["pair"]]
        start = setup["warmup"] + (buy["at"] - setup["start"]) // 300
        end = start + horizon
        peak = float("-inf")
        if rule is not None:
            for cursor in range(start, end - 1):
                net = 10_000 * (bars[cursor]["close"] * factor / bars[start]["open"] - 1)
                peak = max(peak, net)
                if exit_reason(rule, net, peak, cursor - start + 1):
                    end = cursor + 1
                    break
        yield 10_000 * (bars[end]["open"] * factor / bars[start]["open"] - 1)


def main():
    with TestClient(create_app(Path(".local/research/market-cache.sqlite3"), serve_ui=False)) as client:
        validation = list(load(client.app.state.market, VALIDATION))
        ranked_gates = []
        for gate in GATES:
            rows = [performance(day, gate, EXITS[0]) for day in validation]
            count, net = sum(len(row[2]) for row in rows), sum(row[0] for row in rows)
            print("validation gate", gate, net, count, flush=True)
            if count >= 20:
                ranked_gates.append((net, gate))
        _, gate = max(ranked_gates)
        validation_buys = [performance(day, gate, EXITS[0])[2] for day in validation]
        ranking = []
        for exit_ in EXITS:
            results = [value for day, buys in zip(validation, validation_buys, strict=True)
                       for value in paired(day, buys, exit_)]
            score = float(np.mean(results))
            print("validation exit", exit_, score, len(results), flush=True)
            ranking.append((score, exit_))
        exit_ = max(ranking, key=lambda row: row[0])[1]
        print("frozen", gate, exit_, flush=True)

        test = list(load(client.app.state.market, TEST))
        test_buys = [performance(day, gate, EXITS[0])[2] for day in test]
        for label, chosen_gate, chosen_exit in (
            ("baseline", "all", EXITS[0]), ("entry_filter", gate, EXITS[0]), ("combined", gate, exit_)
        ):
            rows = [performance(day, chosen_gate, chosen_exit) for day in test]
            print("test portfolio", label, {"net_cents": sum(row[0] for row in rows),
                                            "max_drawdown_pct": max(row[1] for row in rows),
                                            "trades": sum(len(row[2]) for row in rows),
                                            "positive_days": sum(row[0] > 0 for row in rows)}, flush=True)
        for label, chosen_exit in (("timer_6", EXITS[0]), ("selected_exit", exit_)):
            outcomes = [value for day, buys in zip(test, test_buys, strict=True)
                        for value in paired(day, buys, chosen_exit)]
            print("test paired exit", label, {"entries": len(outcomes),
                                              "mean_bps": float(np.mean(outcomes)) if outcomes else None}, flush=True)


if __name__ == "__main__":
    main()
