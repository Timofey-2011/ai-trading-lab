"""Reprice published coordinator entries against archived 1-minute futures opens."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO, TextIOWrapper
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import httpx

from lab.coordinator_replay import ARCHIVE_NAME
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import REPORT as PRIMARY_REPORT


ROOT = Path(".local")
REPORT = ROOT / "coordinator-entry-minutes.json"
DELAYS = (0, 1, 5, 15, 60)
BINANCE_REPORT = ROOT / "coordinator-entry-minutes-binance.json"


@lru_cache(maxsize=32)
def quotes(day, asset):
    path = ROOT / "research" / "futures" / "1m" / f"{day}-{asset}.json"
    if not path.is_file():
        return {}, []
    snapshot = json.loads(path.read_bytes())
    if (snapshot["source"], snapshot["interval"], snapshot["pair"]) != ("binance-usdm-perpetual", "1m", asset):
        raise ValueError(f"Unexpected candle source in {path}")
    return {bar["time"]: bar["open"] for bar in snapshot["bars"] if bar["closed"]}, snapshot["funding"]


def day_at(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()


def public_quotes(client, day, asset):
    url = f"https://data.binance.vision/data/futures/um/daily/klines/{asset}/1m/{asset}-1m-{day}.zip"
    for attempt in range(3):
        try:
            response = client.get(url)
            if response.status_code == 404:
                return {}, "missing"
            response.raise_for_status()
            with ZipFile(BytesIO(response.content)) as archive:
                with TextIOWrapper(archive.open(archive.namelist()[0]), encoding="utf-8") as file:
                    return {int(row[0])//1000: float(row[1]) for row in csv.reader(file)
                            if row and row[0].isdigit()}, "ok"
        except httpx.HTTPError:
            if attempt == 2:
                return {}, "unavailable"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binance", action="store_true", help="Use daily Binance public futures archives.")
    args = parser.parse_args()
    mode = json.loads(PRIMARY_REPORT.read_bytes())["primary_allocation"]["mode"]
    with gzip.open(ROOT / ARCHIVE_NAME, "rt", encoding="utf-8") as handle:
        archive = json.load(handle)
    edge = (archive["spread_bps"]/2+archive["slippage_bps"])/10_000
    fee = archive["fee_bps"]/10_000
    fills = [f for f in archive["portfolios"][mode]["fills"] if f["action"] == "open"]
    status = {}
    if args.binance:
        needed = {}
        for fill in fills:
            for delay in DELAYS:
                timestamp = fill["time"]+delay*60
                needed.setdefault((day_at(timestamp), fill["asset"]), set()).add(timestamp)

        def download(key):
            daily, result = public_quotes(client, *key)
            return {at: daily[at] for at in needed[key] if at in daily}, result

        with httpx.Client(timeout=12, limits=httpx.Limits(max_connections=16)) as client:
            with ThreadPoolExecutor(max_workers=16) as pool:
                downloaded = {}
                for key, (bars, result) in zip(needed, pool.map(download, needed), strict=True):
                    downloaded[key] = bars
                    status[result] = status.get(result, 0)+1
                    if len(downloaded) % 100 == 0:
                        print(f"{len(downloaded)}/{len(needed)} archives checked", flush=True)
    rows = []
    quote_mismatch = 0
    for fill in fills:
        timestamp = fill["time"]
        day = day_at(timestamp)
        if args.binance:
            opens, funding = {}, []
            for delay in DELAYS:
                at = timestamp+delay*60
                bars = downloaded[day_at(at), fill["asset"]]
                if at in bars:
                    opens[at] = bars[at]
        else:
            opens, funding = quotes(day, fill["asset"])
        if any(timestamp+n*60 not in opens for n in DELAYS):
            continue
        sign = 1 if fill["side"] == "buy" else -1
        reference = fill["price"]/(1+sign*edge)
        if abs(opens[timestamp]/reference-1) > 1e-8:
            quote_mismatch += 1
            continue
        result = {}
        for minutes in DELAYS:
            delayed = timestamp+minutes*60
            price = opens[delayed]*(1+sign*edge)
            carry = sum(row["rate"]*row["mark"] for row in funding
                        if timestamp*1000 < row["time_ms"] <= delayed*1000)
            result[minutes] = 10_000*((sign*(fill["price"]-price)+(fill["price"]-price)*fee+sign*carry)
                                      /fill["price"])
        rows.append({"utc": timestamp, "asset": fill["asset"], "side": fill["side"],
                     "notional": fill["notional"], "advantage_bps": result})
    if not rows:
        raise ValueError("No matching minute and hourly entries")
    total = sum(row["notional"] for row in rows)
    summary = {}
    for minutes in DELAYS:
        values = [row["advantage_bps"][minutes] for row in rows]
        summary[minutes] = {"median_bps": median(values),
                            "weighted_bps": sum(value*row["notional"] for value, row in zip(values, rows, strict=True))/total,
                            "better": sum(value > 1e-8 for value in values),
                            "worse": sum(value < -1e-8 for value in values)}
    save_report({"mode": mode, "published_entries": len(fills), "entries": rows, "summary": summary,
                 "archive_status": status, "quote_mismatch": quote_mismatch, "funding_included": not args.binance},
                BINANCE_REPORT if args.binance else REPORT)
    print(len(rows), len(fills), summary)


if __name__ == "__main__":
    main()
