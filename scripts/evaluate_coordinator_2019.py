"""Replay the frozen coordinator on the earliest comparable BTC/ETH futures."""

import json
from pathlib import Path

import httpx
import numpy as np

from lab.market import parse_candles
from scripts.carry_market_data import ORIGIN, fetch
from scripts.evaluate_adaptive_entries import HOUR, digest, periods, timestamp
from scripts.evaluate_bounded_coordinator import PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, REPORT as PRIMARY, simulate
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_channel_expansion import performance
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, replay
from scripts.evaluate_walk_forward import save_report


PAIRS = ("BTCUSDT", "ETHUSDT")
DATA = Path(".local/coordinator-2019-20-btc-eth.json")
WARMUP = Path(".local/coordinator-2019-warmup.json")
REPORT = Path(".local/coordinator-2019-20.json")
FIRST_MARK = timestamp("2019-12-23")+11*HOUR


def warmup():
    first = timestamp("2019-12-01")
    if WARMUP.exists():
        rows = json.loads(WARMUP.read_text(encoding="utf-8"))
    else:
        rows = {}
        with httpx.Client(base_url=ORIGIN, timeout=16) as client:
            for pair in PAIRS:
                response = client.get("/fapi/v1/klines", params={"symbol": pair, "interval": "1h",
                                      "startTime": first*1000, "endTime": FIRST_MARK*1000-1, "limit": 1000})
                response.raise_for_status()
                rows[pair] = parse_candles(response.json(), FIRST_MARK)["candles"]
        save_report(rows, WARMUP)
    if any([bar["time"] for bar in rows[pair]] != list(range(first, FIRST_MARK, HOUR)) for pair in PAIRS):
        raise ValueError("Incomplete 2019 signal warm-up")
    return rows


def main():
    archived = fetch(DATA, first=FIRST_MARK, end=timestamp("2021-01-01"), pairs=PAIRS, allow_estimate=True)
    before = warmup()
    contracts = archived["pairs"]
    for pair, series in contracts.items():
        series["trades"] = before[pair] + series["trades"]
        # Placeholder marks in the signal-only warm-up are never used for trade execution or funding.
        series["marks"] = before[pair] + series["marks"]
    data = study_data(contracts)
    market = data[0]
    limits = np.searchsorted(market.times, [timestamp("2019-12-24"), timestamp("2019-12-31")])
    if market.times[limits[0]] < FIRST_MARK:
        raise ValueError("Execution needs real mark prices")
    months = [("2019-12", *limits)] + periods(market, 2020)
    agreement = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    legs = {}
    for case, costs in (("normal", FUTURES), ("stress", STRESS)):
        trend = replay(market, months, costs, agreement, margin_share=1)
        channel = breakout(data, months, Breakout(336, 24, True, .025), costs, margin_share=1)["series"]
        legs[case] = list(zip(trend, channel, strict=True))
    # The partial December run does not enter the coordinator's full-month training history.
    report = {"pairs": PAIRS, "source": archived["source"], "first_public_mark_utc": FIRST_MARK,
              "snapshot_sha256": {p.name: digest(p) for p in (DATA, WARMUP, ORIGINAL)},
              "estimated_funding_marks": {p: sum("mark_source" in r for r in s["funding"]) for p, s in contracts.items()},
              "primary": {"lookback": PRIMARY_LOOKBACK, "orientation": PRIMARY_ORIENTATION}, "results": {}}
    for case, rows in legs.items():
        variants = {
            "partial_2019_equal": simulate(rows[:1], legs["stress"][:1], 1, fixed=.50),
            "2020_coordinator": simulate(rows[1:], legs["stress"][1:], PRIMARY_LOOKBACK, PRIMARY_ORIENTATION),
            "2020_equal": simulate(rows[1:], legs["stress"][1:], 1, fixed=.50)}
        report["results"][case] = {name: {"series": series, "summary": performance(series)}
                                   for name, series in variants.items()}
        print(case, {name: round(row["summary"]["compounded_pct"], 2)
                     for name, row in report["results"][case].items()})
    if PRIMARY.exists():
        frozen = json.loads(PRIMARY.read_text(encoding="utf-8"))
        report["2020_three_coin_oct_dec"] = {
            case: performance([r for r in frozen["results"][case]["selected"]["series"] if r["month"].startswith("2020")])
            for case in ("normal", "stress")}
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
