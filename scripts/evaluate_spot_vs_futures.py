"""Compare spot and perpetual portfolios on aligned, previously unused futures days."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.market_day import DayStart, load_day, market_votes
from lab.research_archive import ROOT
from lab.walk_forward import bootstrap_days
from scripts.evaluate_day_rl import replay as replay_spot
from scripts.evaluate_futures_direction import BUDGET, ORIGIN, PAIRS, WARMUP, load_pair, replay as replay_futures
from scripts.evaluate_walk_forward import save_report


WINDOWS = (tuple(date(2026, 11, day) for day in (4, 9, 12, 17, 24, 28)),
           tuple(date(2026, 12, day) for day in (1, 2, 4, 6, 8, 11)))
HORIZONS = (5, 30, 60)
TARGET = .75
SMALL_LOSS_CENTS = round(BUDGET * 100 * .0025)
SPOT = ExecutionCosts(10, 4, 3)
FUTURES = ExecutionCosts(5, 4, 3)
STRESS = ExecutionCosts(10, 8, 6)
OUTPUT = Path(".local/spot-vs-futures.json")
MODES = ("spot", "futures", "short_signals", "short_timer")


def votes_for(candles):
    count = len(next(iter(candles.values()))) - WARMUP
    return [{pair: market_votes(bars[:WARMUP + index + 1], "5m") for pair, bars in candles.items()}
            for index in range(count)]


def short_controls(votes):
    signal_short = [{pair: {**vote, "vote": "down"} if vote["vote"] != "skip" else vote
                     for pair, vote in row.items()} for row in votes]
    periodic = [{pair: {"vote": "down" if cursor % 12 == 0 else "skip", "up": 0, "down": 3, "strength": 0}
                 for pair in PAIRS} for cursor in range(len(votes))]
    return signal_short, periodic


def result_cents(row):
    return {key: round(row[field] * 100) for key, field in (
        ("net_cents", "net"), ("fees_cents", "fees"), ("funding_cents", "funding"), ("friction_cents", "friction"),
        ("long_net_cents", "long_net"), ("short_net_cents", "short_net"),
    )} | {key: row[key] for key in ("trades", "wins", "drawdown_pct", "longs", "shorts")}


def evaluate(day, setup, candles, spot_votes, futures, futures_votes, shorts, periodic, horizon, spot_costs, futures_costs):
    cutoff = setup["count"] - 1 - horizon
    filtered = [{pair: {**vote, "vote": "skip"} if vote["vote"] == "down" or cursor >= cutoff else vote
                 for pair, vote in votes.items()} for cursor, votes in enumerate(spot_votes)]
    _, spot = replay_spot({**setup, **vars(spot_costs), "horizon": horizon, "entry_allocation_pct": 20}, candles,
                          filtered, "ensemble")
    outputs = {"spot": {**spot, "longs": spot["trades"], "shorts": 0, "funding_cents": 0,
                        "long_net_cents": spot["net_cents"], "short_net_cents": 0}}
    for mode, votes in zip(MODES[1:], (futures_votes, shorts, periodic), strict=True):
        sides = ("up", "down") if mode == "futures" else ("down",)
        outputs[mode] = result_cents(replay_futures(day, futures, votes, sides, futures_costs,
                                                    horizon=horizon, entry_cutoff=cutoff))
    return outputs


def summarize(rows, small_loss=SMALL_LOSS_CENTS):
    net = [row["net_cents"] for row in rows]
    states = {"positive_days": sum(value > 0 for value in net), "flat_days": sum(value == 0 for value in net),
              "small_loss_days": sum(-small_loss <= value < 0 for value in net),
              "larger_loss_days": sum(value < -small_loss for value in net)}
    fields = ("net_cents", "trades", "wins", "fees_cents", "friction_cents", "funding_cents",
              "longs", "shorts", "long_net_cents", "short_net_cents")
    return {**states, **{key: sum(row.get(key, 0) for row in rows) for key in fields},
            "days": len(rows), "active_days": sum(row["trades"] > 0 for row in rows),
            "acceptable_day_rate": (states["positive_days"] + states["flat_days"] + states["small_loss_days"]) / len(rows),
            "max_drawdown_pct": max(row.get("drawdown_pct", 0) for row in rows),
            "mean_daily_net_ci95_cents": bootstrap_days(net)}


def main():
    report = {"pairs": PAIRS, "budget_cents": BUDGET * 100, "small_loss_cents": SMALL_LOSS_CENTS, "target": TARGET,
              "horizons_minutes": HORIZONS, "snapshots": {}, "windows": [], "status": "running",
              "spot_costs": vars(SPOT), "futures_costs": vars(FUTURES), "stress_costs_both_venues": vars(STRESS)}
    with (
        TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as app,
        httpx.Client(base_url=ORIGIN, timeout=16, transport=httpx.HTTPTransport(retries=2)) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        for days in WINDOWS:
            daily = {}
            for day in days:
                config = DayStart(day=day, budget=BUDGET * 100, pairs=list(PAIRS), interval="5m", request_id=uuid4())
                setup, candles = load_day(app.app.state.market, config)
                contracts = dict(zip(PAIRS, pool.map(lambda pair: load_pair(client, day, pair, "5m"), PAIRS), strict=True))
                assert tuple(candles) == PAIRS and setup["warmup"] == WARMUP
                assert all([bar["time"] for bar in candles[pair]] ==
                           [bar["time"] for bar in contracts[pair]["bars"]] for pair in PAIRS)
                spot_votes = votes_for(candles)
                futures_votes = votes_for({pair: data["bars"] for pair, data in contracts.items()})
                shorts, periodic = short_controls(futures_votes)
                report["snapshots"][str(day)] = {
                    name: sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
                    for name, snapshot in (("binance_spot", candles), ("binance_usdm_perpetual", contracts))}
                daily[str(day)] = {str(minutes): {
                    "standard": evaluate(day, setup, candles, spot_votes, contracts, futures_votes, shorts, periodic,
                                         minutes // 5, SPOT, FUTURES),
                    "stress": evaluate(day, setup, candles, spot_votes, contracts, futures_votes, shorts, periodic,
                                       minutes // 5, STRESS, STRESS),
                } for minutes in HORIZONS}
                print("completed", day, flush=True)
            totals = {str(minutes): {case: {mode: summarize([data[str(minutes)][case][mode] for data in daily.values()])
                                            for mode in MODES}
                                     for case in ("standard", "stress")} for minutes in HORIZONS}
            report["windows"].append({"dates_moscow": [str(day) for day in days], "totals": totals, "daily": daily})
            save_report(report, OUTPUT)
    combined = {}
    for minutes in map(str, HORIZONS):
        combined[minutes] = {
            case: {mode: summarize([data[minutes][case][mode] for window in report["windows"]
                                    for data in window["daily"].values()]) for mode in MODES}
            for case in ("standard", "stress")}
    passed = []
    for minutes in map(str, HORIZONS):
        checks = [window["totals"][minutes][case] for window in report["windows"] for case in ("standard", "stress")]
        if all(row["futures"]["acceptable_day_rate"] >= TARGET
               and row["futures"]["active_days"] >= row["futures"]["days"] * TARGET
               and row["futures"]["net_cents"] > max(0, *(row[mode]["net_cents"] for mode in MODES if mode != "futures"))
               for row in checks):
            passed.append(int(minutes))
    report.update(status="completed", combined=combined, passed_horizons_minutes=passed)
    save_report(report, OUTPUT)
    print(json.dumps({minutes: {mode: (row["net_cents"], row["acceptable_day_rate"], row["trades"])
                               for mode, row in cases["standard"].items()} for minutes, cases in combined.items()}), flush=True)


if __name__ == "__main__":
    main()
