"""Train the RL coordinator chronologically, then compare frozen portfolios."""

import argparse
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from lab import day_rl
from lab.main import create_app
from lab.market_day import DayStart, load_day, market_votes, step_day
from scripts.evaluate_day_exits import PAIRS


TRAIN = tuple(date(2026, 2, day) for day in (2, 5, 9, 12, 16, 19, 23, 26))
TEST = tuple(date(2026, 3, day) for day in (2, 5, 8, 11, 14, 17, 21, 25))


def replay(setup, candles, votes, policy, checkpoint=None):
    budget = setup["budget"]
    state = {"cash": budget, "positions": {}, "orders": [], "fees": 0}
    if policy in day_rl.RL_POLICIES:
        state["rl"] = day_rl.new_checkpoint(checkpoint)
    if policy == "cash":
        return state, {"net_cents": 0, "fees_cents": 0, "friction_cents": 0,
                       "trades": 0, "wins": 0, "drawdown_pct": 0.0}
    if policy in day_rl.RL_POLICIES:
        setup = {**setup, "exit_policy": policy}
    peak, drawdown = budget, 0.0
    for cursor, observed in enumerate(votes):
        if policy == "timer":
            observed = {pair: {**vote, "vote": "skip"} if vote["vote"] == "down" else vote
                        for pair, vote in observed.items()}
        state, _ = step_day({"setup": setup, "candles": candles, "cursor": cursor, "state": state},
                            observed_votes=observed)
        peak = max(peak, state["equity"])
        drawdown = max(drawdown, (peak - state["equity"]) / peak)
    closed = [fill for fill in state["fills"] if fill["side"] == "sell"]
    assert not state["positions"] and not state["orders"]
    return state, {
        "net_cents": state["equity"] - budget, "fees_cents": state["fees"], "friction_cents": state.get("friction", 0),
        "trades": len(closed), "wins": sum(fill["result"] > 0 for fill in closed),
        "drawdown_pct": round(drawdown * 100, 4),
    }


def run(market, dates, phase, policies, checkpoint, *, spread_bps=0, slippage_bps=0):
    results = {policy: [] for policy in policies}
    for day in dates:
        config = DayStart(day=day, budget=250_000, pairs=PAIRS, spread_bps=spread_bps,
                          slippage_bps=slippage_bps, request_id=uuid4())
        setup, candles = load_day(market, config)
        if setup["pairs"] != PAIRS:
            raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
        digest = sha256(json.dumps(candles, sort_keys=True).encode()).hexdigest()
        votes = [
            {pair: market_votes(bars[:setup["warmup"] + cursor + 1], setup["interval"])
             for pair, bars in candles.items()}
            for cursor in range(setup["count"])
        ]
        print(phase, day, setup["source"], setup["interval"], setup["count"], len(candles),
              "candles_sha256", digest, flush=True)
        for policy in policies:
            if policy == "rl_from_scratch":
                state, metrics = replay(setup, candles, votes, "rl")
            else:
                state, metrics = replay(setup, candles, votes, policy, checkpoint)
            if policy == "rl":
                checkpoint = state["rl"]
            results[policy].append(metrics)
            print(policy, metrics, flush=True)
    for policy, rows in results.items():
        totals = {key: sum(row[key] for row in rows)
                  for key in ("net_cents", "fees_cents", "friction_cents", "trades", "wins")}
        print(phase, policy, len(rows), totals | {"max_day_drawdown_pct": max(row["drawdown_pct"] for row in rows),
                                                "positive_days": sum(row["net_cents"] > 0 for row in rows)})
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=date.fromisoformat, default=TRAIN)
    parser.add_argument("--test", nargs="+", type=date.fromisoformat, default=TEST)
    parser.add_argument("--spread-bps", type=int, default=0)
    parser.add_argument("--slippage-bps", type=int, default=0)
    parser.add_argument("--online-control", action="store_true", help="Also train from scratch separately on each test day.")
    args = parser.parse_args()
    train, test = sorted(set(args.train)), sorted(set(args.test))
    if train[-1] >= test[0]:
        parser.error("All training days must precede every test day.")
    if not all(0 <= value <= 100 for value in (args.spread_bps, args.slippage_bps)):
        parser.error("Spread and slippage must be between 0 and 100 bps.")
    costs = {"spread_bps": args.spread_bps, "slippage_bps": args.slippage_bps}
    print("costs", costs, flush=True)
    print("q_learning", {"version": day_rl.VERSION, "seed": day_rl.SEED, "alpha": day_rl.ALPHA,
                         "gamma": day_rl.GAMMA, "epsilon": day_rl.EPSILON}, flush=True)
    with TestClient(create_app(Path(".local/research/market-cache.sqlite3"), serve_ui=False)) as client:
        market = client.app.state.market
        checkpoint = run(market, train, "train", ("rl",), None, **costs)
        print("checkpoint", {"updates": checkpoint["updates"], "states": len(checkpoint["q"])}, flush=True)
        policies = ("rl_frozen", "ensemble", "timer", "cash")
        if args.online_control:
            policies = ("rl_from_scratch", *policies)
        run(market, test, "test", policies, checkpoint, **costs)


if __name__ == "__main__":
    main()
