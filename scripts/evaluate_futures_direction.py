"""Compare long and short signals on public USDⓈ-M futures data in a virtual portfolio."""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import time as clock

import httpx

from lab import day_rl
from lab.execution import ExecutionCosts
from lab.market import INTERVALS, numeric, parse_candles, parse_flow_candles
from lab.market_day import Moscow, market_votes
from scripts.evaluate_walk_forward import save_report


ORIGIN = "https://fapi.binance.com"
PAIRS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
DAYS = (
    tuple(date(2026, 10, day) for day in (2, 5, 8, 11, 14, 17)),
    tuple(date(2026, 11, day) for day in (2, 6, 10, 14, 18, 22)),
)
WARMUP = 48
SHORT_INTERVAL_LOOKBACK = 96
BUDGET = 2_500
COSTS = ExecutionCosts(5, 4, 3)
STRESS = ExecutionCosts(10, 6, 5)
BEFORE_TRADE_COSTS = ExecutionCosts(0)


def load_pair(client, day, pair, interval, *, require_flow=False):
    root = Path(".local/research/futures")
    cache = (root if interval == "5m" else root / interval) / f"{day}-{pair}.json"
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None
    flow_fields = {"quote_volume", "taker_buy_quote_volume"}
    if cached and (not require_flow or all(flow_fields <= bar.keys() for bar in cached["bars"])):
        return cached
    start = int(datetime.combine(day, time(), Moscow).timestamp())
    step = INTERVALS[interval]
    count = 86400 // step
    first, end = start - WARMUP * step, start + 86400
    response = client.get("/fapi/v1/klines", params={"symbol": pair, "interval": interval, "limit": WARMUP + count,
                                                   "startTime": first * 1000, "endTime": end * 1000 - 1})
    response.raise_for_status()
    parse = parse_flow_candles if require_flow else parse_candles
    bars = parse(response.json(), clock())["candles"]
    if [bar["time"] for bar in bars] != list(range(first, end, step)) or any(
        not bar["closed"] or bar["close_time"] != bar["time"] + step for bar in bars
    ):
        raise ValueError(f"{day} {pair}: incomplete futures candles.")
    if cached:
        if [{key: value for key, value in bar.items() if key not in flow_fields} for bar in bars] != cached["bars"]:
            raise ValueError(f"{day} {pair}: futures candles differ from the cached snapshot.")
        snapshot = {**cached, "bars": bars, "flow_observed_at": clock()}
        save_report(snapshot, cache)
        return snapshot
    response = client.get("/fapi/v1/fundingRate", params={"symbol": pair, "startTime": start * 1000,
                                                        "endTime": end * 1000 - 1, "limit": 1000})
    response.raise_for_status()
    funding = sorted(({"time_ms": row["fundingTime"], "rate": numeric(row["fundingRate"]),
                       "mark": numeric(row["markPrice"])} for row in response.json()), key=lambda row: row["time_ms"])
    if not funding or any(row["mark"] <= 0 or not start * 1000 <= row["time_ms"] < end * 1000 for row in funding):
        raise ValueError(f"{day} {pair}: missing or invalid futures funding history.")
    snapshot = {"source": "binance-usdm-perpetual", "origin": ORIGIN, "pair": pair, "day": day.isoformat(), "interval": interval,
                "observed_at": clock(), "bars": bars, "funding": funding}
    save_report(snapshot, cache)
    return snapshot


def funding_payment(position, rates, exit_at):
    """Accrue over (entry, exit] from rates ordered by settlement timestamp."""
    left = bisect_right(rates, position["at"] * 1000, key=lambda row: row["time_ms"])
    right = bisect_right(rates, exit_at * 1000, key=lambda row: row["time_ms"])
    return sum(-position["direction"] * position["units"] * row["mark"] * row["rate"]
               for row in rates[left:right])


def fill_price(price, side, costs):
    edge = float(costs.edge)
    return price * (1 + side * edge)


def settlement(position, price, rates, at, costs):
    exit_price = fill_price(price, -position["direction"], costs)
    funding = funding_payment(position, rates, at)
    fees = position["units"] * exit_price * float(costs.fee_rate)
    net = position["direction"] * position["units"] * (exit_price - position["entry_price"]) + funding - fees
    return net, funding, fees


def signal_return(bars, rates, cursor, direction, costs, horizon):
    entry, exit_ = (bars[WARMUP + cursor + offset] for offset in (1, 1 + horizon))
    price = fill_price(entry["open"], direction, costs)
    position = {"direction": direction, "units": 1 / price, "entry_price": price, "at": entry["time"]}
    net, _, _ = settlement(position, exit_["open"], rates, exit_["time"], costs)
    return 10_000 * (net - float(costs.fee_rate))


def replay(day, snapshots, votes, directions, costs, *, horizon, entry_cutoff, learn=False,
           frozen_policy=None, signal_exits=False, warmup=WARMUP):
    free = peak = BUDGET
    max_drawdown = fees = funding = friction = 0.0
    positions, pending, outcomes = {}, [], []
    checkpoint = day_rl.new_checkpoint(frozen_policy)
    actions = Counter()
    queued_exits = set()
    for index, observed in enumerate(votes):
        bars = {pair: snapshots[pair]["bars"][warmup + index] for pair in PAIRS}
        at = bars[PAIRS[0]]["time"]
        for pair in tuple(positions):
            position = positions[pair]
            if position["expires"] != index and pair not in queued_exits:
                continue
            net, payment, close_fee = settlement(position, bars[pair]["open"], snapshots[pair]["funding"], at, costs)
            free += position["margin"] + net
            fees += close_fee
            funding += payment
            friction += position["units"] * abs(fill_price(bars[pair]["open"], -position["direction"], costs)
                                                - bars[pair]["open"])
            outcomes.append((position["direction"], net - position["entry_fee"]))
            del positions[pair]
        for pair, direction, limit in pending:
            margin = min(limit, free) / (1 + float(costs.fee_rate))
            entry_fee = margin * float(costs.fee_rate)
            price = fill_price(bars[pair]["open"], direction, costs)
            friction += (margin / price) * abs(price - bars[pair]["open"])
            free -= margin + entry_fee
            fees += entry_fee
            positions[pair] = {"margin": margin, "entry_price": price, "entry_fee": entry_fee, "units": margin / price,
                               "direction": direction, "at": at, "expires": index + horizon}

        marked = {}
        for pair, position in positions.items():
            pnl = position["direction"] * position["units"] * (bars[pair]["close"] - position["entry_price"])
            pnl += funding_payment(position, snapshots[pair]["funding"], bars[pair]["close_time"] - .001)
            marked[pair] = position["margin"] + pnl
            if marked[pair] <= 0:
                raise ValueError("This unleveraged research model encountered exhausted position collateral.")
        equity = free + sum(marked.values())
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, 100 * (peak - equity) / peak)
        has_time = index < entry_cutoff
        eligible = {pair: 1 if vote["vote"] == "up" else -1 for pair, vote in observed.items()
                    if has_time and vote["vote"] in directions and pair not in positions}
        allow = allow_exits = True
        if learn:
            rl_votes = {pair: {"vote": "up" if pair in eligible else "skip"} for pair in PAIRS}
            rl_positions = {pair: {"value": marked[pair], "cost": pos["margin"] + pos["entry_fee"],
                                   "expires": pos["expires"] - 1} for pair, pos in positions.items()}
            observation = ((None, ()) if index == len(votes) - 1 else
                           day_rl.observe(rl_votes, rl_positions, equity * 100, free * 100, index, len(votes), 3))
            checkpoint, event = day_rl.decide(checkpoint, observation=observation, equity=equity, budget=BUDGET,
                                              train=True, day=day.isoformat(), index=index)
            allow = day_rl.ACTIONS.get(event["action"], (False, False))[0]
        if frozen_policy is not None:
            rl_positions = {pair: {"value": marked[pair], "cost": pos["margin"] + pos["entry_fee"],
                                   "expires": pos["expires"] - 1} for pair, pos in positions.items()}
            observation = ((None, ()) if index == len(votes) - 1 else
                           day_rl.observe(observed, rl_positions, equity * 100, free * 100, index, len(votes), 3))
            checkpoint, event = day_rl.decide(checkpoint, observation=observation, equity=equity, budget=BUDGET,
                                              train=False, day=day.isoformat(), index=index)
            allow, allow_exits = day_rl.ACTIONS.get(event["action"], (False, False))
            if event["action"] is not None:
                actions[event["action"]] += 1
        queued_exits = ({pair for pair, position in positions.items()
                         if observed[pair]["vote"] == "down" and position["direction"] == 1
                         and position["expires"] > index + 1} if signal_exits and allow_exits else set())
        pending = []
        if allow:
            ranked = sorted(eligible, key=lambda pair: (abs(observed[pair]["up"] - observed[pair]["down"]),
                                                        observed[pair]["strength"], pair), reverse=True)
            available = free
            exits_next = queued_exits | {pair for pair, pos in positions.items() if pos["expires"] == index + 1}
            slots = 3 - len(positions) + (len(exits_next) if signal_exits else 0)
            for pair in ranked[:slots]:
                limit = min(available, equity * .20)
                if limit > 0:
                    pending.append((pair, eligible[pair], limit))
                    available -= limit
    assert not positions and not pending and not queued_exits
    assert abs(sum(net for _, net in outcomes) - (free - BUDGET)) < 1e-8
    diagnostics = {}
    if frozen_policy is not None:
        assert checkpoint["q"] == frozen_policy["q"] and checkpoint["day_updates"] == 0
        diagnostics = {"rl_actions": dict(actions), "rl_updates": checkpoint["day_updates"]}
    return {**diagnostics, "net": free - BUDGET, "fees": fees, "funding": funding, "friction": friction, "drawdown_pct": max_drawdown,
            "trades": len(outcomes), "wins": sum(net > 0 for _, net in outcomes),
            "longs": sum(side == 1 for side, _ in outcomes), "shorts": sum(side == -1 for side, _ in outcomes),
            "long_net": sum(net for side, net in outcomes if side == 1),
            "short_net": sum(net for side, net in outcomes if side == -1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", choices=("1m", "5m"), default="5m")
    parser.add_argument("--hold-minutes", nargs="+", type=int, default=[30])
    parser.add_argument("--fee-bps", type=int, default=COSTS.fee_bps)
    parser.add_argument("--output", type=Path, default=Path(".local/futures-direction.json"))
    args = parser.parse_args()
    step_minutes = INTERVALS[args.interval] // 60
    if any(value < step_minutes or value > 120 or value % step_minutes for value in args.hold_minutes):
        parser.error("Holding periods must be multiples of the candle duration, up to 120 minutes.")
    if not 0 <= args.fee_bps <= 100:
        parser.error("Fee must be between 0 and 100 basis points.")
    horizons = {minutes: minutes // step_minutes for minutes in sorted(set(args.hold_minutes))}
    costs = ExecutionCosts(args.fee_bps, COSTS.spread_bps, COSTS.slippage_bps)
    stress = ExecutionCosts(args.fee_bps + STRESS.fee_bps - COSTS.fee_bps, STRESS.spread_bps, STRESS.slippage_bps)
    policies = {"long": (("up",), False), "short": (("down",), False), "both": (("up", "down"), False),
                "rl_long": (("up",), True), "rl_both": (("up", "down"), True)}
    lookback = SHORT_INTERVAL_LOOKBACK if args.interval == "1m" else None
    count = 1440 // step_minutes
    cutoff = count - max(horizons.values()) - 1
    report = {"pairs": PAIRS, "source": ORIGIN, "interval": args.interval, "history_bars": lookback,
              "costs": vars(costs), "higher_costs": vars(stress), "budget": BUDGET, "day_windows": []}
    with httpx.Client(base_url=ORIGIN, timeout=12) as client, ThreadPoolExecutor(max_workers=3) as pool:
        for dates in DAYS:
            daily = []
            signals = {minutes: {"up": [], "down": []} for minutes in horizons}
            for day in dates:
                snapshots = dict(zip(PAIRS, pool.map(lambda pair: load_pair(client, day, pair, args.interval), PAIRS),
                                     strict=True))
                votes = []
                for cursor in range(count):
                    end = WARMUP + cursor + 1
                    start = max(0, end - lookback) if lookback else 0
                    votes.append({pair: market_votes(snapshot["bars"][start:end], args.interval)
                                  for pair, snapshot in snapshots.items()})
                for cursor in range(cutoff):
                    for pair, vote in votes[cursor].items():
                        direction = vote["vote"]
                        if direction in ("up", "down"):
                            snapshot = snapshots[pair]
                            signal = (snapshot["bars"], snapshot["funding"], cursor, 1 if direction == "up" else -1)
                            for minutes, horizon in horizons.items():
                                signals[minutes][direction].append((signal_return(*signal, costs, horizon),
                                                                    signal_return(*signal, BEFORE_TRADE_COSTS, horizon)))
                data = {"day": day.isoformat(), "snapshots": {
                    pair: sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
                    for pair, snapshot in snapshots.items()}}
                data["horizons"] = {}
                for minutes, horizon in horizons.items():
                    rows = {}
                    for name, (directions, learn) in policies.items():
                        options = {"horizon": horizon, "entry_cutoff": cutoff, "learn": learn}
                        rows[name] = replay(day, snapshots, votes, directions, costs, **options)
                        rows[f"{name}_stress"] = replay(day, snapshots, votes, directions, stress, **options)
                    data["horizons"][minutes] = rows
                daily.append(data)
                print("completed", day, flush=True)
            windows = {}
            for minutes in horizons:
                totals = {}
                for name in (*policies, *(f"{name}_stress" for name in policies)):
                    rows = [day["horizons"][minutes][name] for day in daily]
                    totals[name] = {key: sum(row[key] for row in rows)
                                    for key in ("net", "fees", "funding", "longs", "shorts", "long_net", "short_net")}
                    totals[name]["max_day_drawdown_pct"] = max(row["drawdown_pct"] for row in rows)
                windows[minutes] = {
                    "totals": totals,
                    "signals": {direction: {"count": len(values),
                                            "mean_bps": mean(net for net, _ in values) if values else None,
                                            "before_trade_costs_bps": mean(gross for _, gross in values) if values else None}
                                for direction, values in signals[minutes].items()},
                }
                print(dates[0], dates[-1], minutes, totals, flush=True)
            report["day_windows"].append({"days": daily, "horizons": windows, "cash_net": 0})
            save_report(report, args.output)


if __name__ == "__main__":
    main()
