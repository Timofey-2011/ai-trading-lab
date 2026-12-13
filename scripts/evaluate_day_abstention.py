"""Compare the default and strict ensemble on identical market snapshots."""

import argparse
from collections import Counter
from datetime import date
from decimal import Decimal
from uuid import uuid4

from fastapi.testclient import TestClient

from lab.day_exit import WAIT_BARS
from lab.main import create_app
from lab.market_day import DayStart, load_day, step_day
from scripts.evaluate_day_exits import PAIRS


POLICIES = ("ensemble", "ensemble_strict")


def evaluate(setup, candles, policy):
    day = {"setup": {**setup, "exit_policy": policy}, "candles": candles, "cursor": 0,
           "state": {"cash": setup["budget"], "positions": {}, "orders": [], "fees": 0}}
    counts = Counter()
    fee = Decimal(setup["fee_bps"]) / 10_000
    opens = {pair: {bar["time"]: index for index, bar in enumerate(bars)} for pair, bars in candles.items()}
    for cursor in range(setup["count"]):
        day["cursor"] = cursor
        day["state"], event = step_day(day)
        counts["withheld"] += sum("withheld" in vote for vote in event["votes"].values())
        for fill in event["fills"]:
            side = fill["side"]
            counts[f"{side}_fills"] += 1
            if "signal_margin" not in fill:
                reason = "day_end" if cursor == setup["count"] - 1 else "timer"
                counts[reason] += 1
                continue
            strength = "two" if fill["signal_margin"] == 2 else "three_plus"
            pair = fill["pair"]
            index = opens[pair][fill["at"]]
            bars = candles[pair]
            if index + WAIT_BARS >= len(bars):
                counts[f"{side}_unscored"] += 1
                continue
            early = Decimal(str(fill["price"]))
            late = Decimal(str(bars[index + WAIT_BARS]["open"]))
            difference = late * (1 - fee) - early * (1 + fee) if side == "buy" else early - late
            if difference == 0:
                counts[f"{side}_ties"] += 1
            else:
                counts[f"{side}_{strength}_scored"] += 1
                counts[f"{side}_{strength}_correct"] += int(difference > 0)
    counts["result_cents"] = day["state"]["equity"] - setup["budget"]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("days", nargs="+", type=date.fromisoformat)
    args = parser.parse_args()
    totals = {policy: Counter() for policy in POLICIES}
    with TestClient(create_app()) as client:
        for day in sorted(set(args.days)):
            config = DayStart(day=day, budget=250_000, pairs=PAIRS, interval="5m", request_id=uuid4())
            setup, candles = load_day(client.app.state.market, config)
            if setup["pairs"] != PAIRS:
                raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
            print(day, setup["source"], "cached:", setup["cached"], flush=True)
            for policy in POLICIES:
                counts = evaluate(setup, candles, policy)
                totals[policy].update(counts)
                print(policy, dict(counts), flush=True)
    for policy, counts in totals.items():
        print("total", policy, dict(counts))


if __name__ == "__main__":
    main()
