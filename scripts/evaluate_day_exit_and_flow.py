"""Reprice fixed saved entries under different exits and a public taker-flow confirmation."""

import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from statistics import mean

import httpx

from lab.agents import cents
from lab.execution import ExecutionCosts
from lab.market import BASE_URL, INTERVALS, numeric
from lab.market_day import market_votes
from lab.order_flow import FLOW_BARS, MIN_SELL_SHARE, taker_sell_share
from scripts.evaluate_walk_forward import save_report


DAY_IDS = (12, 17, 22, 26)
CHOICES = {
    "timer6": (6, None), "timer12": (12, None), "timer24": (24, None), "end": (None, None),
    "timer6_down": (6, "down"), "timer12_down": (12, "down"), "timer24_down": (24, "down"),
    "down_only": (None, "down"), "timer12_down_flow": (12, "flow"), "down_flow_only": (None, "flow"),
}


def load_flow(client, pair, bars, interval):
    response = client.get("/api/v3/klines", params={"symbol": pair, "interval": interval, "limit": len(bars),
                                                   "startTime": bars[0]["time"] * 1000,
                                                   "endTime": bars[-1]["close_time"] * 1000 - 1})
    response.raise_for_status()
    rows = response.json()
    flow = []
    for row, bar in zip(rows, bars, strict=True):
        if int(row[0]) != bar["time"] * 1000 or int(row[6]) + 1 != bar["close_time"] * 1000:
            raise ValueError(f"{pair}: the order-flow timestamps do not match the saved snapshot.")
        if tuple(map(numeric, row[1:6])) != tuple(bar[key] for key in ("open", "high", "low", "close", "volume")):
            raise ValueError(f"{pair}: the source revised a saved candle.")
        total, taker_buy = map(numeric, (row[7], row[10]))
        if not 0 <= taker_buy <= total:
            raise ValueError(f"{pair}: invalid taker volume.")
        flow.append((total, taker_buy))
    return flow


def sell_pressure(flow, cursor):
    share = taker_sell_share(flow[cursor + 1 - FLOW_BARS:cursor + 1])
    return share is not None and share >= MIN_SELL_SHARE


def exit_at(entry, last, choice, down, flow):
    horizon, filter_ = choice
    deadline = min(last, entry + horizon) if horizon is not None else last
    if filter_ is not None:
        for cursor in range(entry, deadline):
            if down[cursor] and (filter_ == "down" or flow[cursor]):
                return cursor + 1, True
    return deadline, False


def compare_day(setup, candles, fills, order_flow):
    costs = ExecutionCosts.from_setup(setup)
    first = setup["warmup"]
    step = INTERVALS[setup["interval"]]
    starts = setup["start"]
    opportunities = {name: [] for name in ("actual", *CHOICES)}
    for pair, bars in candles.items():
        down = [False] * first + [market_votes(bars[:index + 1], setup["interval"])["vote"] == "down"
                                 for index in range(first, len(bars) - 1)]
        flow = [sell_pressure(order_flow[pair], index) if index + 1 >= FLOW_BARS else False
                for index in range(len(bars))]
        reference = Decimal(str(bars[first]["open"]))
        for fill in fills:
            if fill["pair"] != pair:
                continue
            if fill["side"] == "sell":
                opportunities["actual"].append((fill["result"], False))
                continue
            entry = first + (fill["at"] - starts) // step
            cost = fill["amount"] + fill["fee"]
            original_open = Decimal(str(bars[entry]["open"])) / reference
            units = Decimal(fill["amount"]) / costs.price(original_open, "buy")
            for name, choice in CHOICES.items():
                exit_, triggered = exit_at(entry, len(bars) - 1, choice, down, flow)
                price = costs.price(Decimal(str(bars[exit_]["open"])) / reference, "sell")
                amount = cents(units * price)
                net = amount - cents(amount * costs.fee_rate) - cost
                opportunities[name].append((net, triggered))
    return opportunities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", type=int, default=DAY_IDS)
    args = parser.parse_args()
    rows = {}
    with sqlite3.connect("file:.local/lab.sqlite3?mode=ro", uri=True) as db:
        for day_id in dict.fromkeys(args.ids):
            result = db.execute("SELECT setup,candles,state,cursor FROM market_days WHERE id=?", (day_id,)).fetchone()
            if result is None:
                raise ValueError(f"Saved day #{day_id} is missing.")
            setup, candles, state = map(json.loads, result[:3])
            if result[3] != setup["count"]:
                raise ValueError(f"Saved day #{day_id} is incomplete.")
            if setup["source"] != "binance-spot":
                raise ValueError(f"Saved day #{day_id} does not contain Binance Spot candles.")
            rows[day_id] = (setup, candles, state)
    data = {"source": BASE_URL, "flow_bars": FLOW_BARS, "minimum_sell_share": MIN_SELL_SHARE, "days": []}
    totals = {name: [] for name in ("actual", *CHOICES)}
    with httpx.Client(base_url=BASE_URL, timeout=10) as client, ThreadPoolExecutor(max_workers=4) as threads:
        for day_id, (setup, candles, state) in rows.items():
            flow = dict(zip(candles, threads.map(lambda pair: load_flow(client, pair, candles[pair], setup["interval"]),
                                                candles), strict=True))
            choices = compare_day(setup, candles, state["fills"], flow)
            assert sum(value for value, _ in choices["actual"]) == state["equity"] - setup["budget"]
            data["days"].append({"id": day_id, "date": setup["day"], "source": setup["source"],
                                 "costs": vars(ExecutionCosts.from_setup(setup)),
                                 "outcomes": {name: sum(value for value, _ in items) for name, items in choices.items()}})
            for name, items in choices.items():
                totals[name].extend(items)
            print(data["days"][-1], flush=True)
    data["totals"] = {name: {"trades": len(items), "net_cents": sum(value for value, _ in items),
                             "average_cents": mean(value for value, _ in items) if items else None,
                             "wins": sum(value > 0 for value, _ in items),
                             "early_exits": sum(triggered for _, triggered in items)}
                      for name, items in totals.items()}
    save_report(data, Path(".local/day-exit-and-flow.json"))
    print(data["totals"])


if __name__ == "__main__":
    main()
