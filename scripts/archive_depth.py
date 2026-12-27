"""Import sourced historical depth snapshots or capture Binance's public order book."""

import argparse
import csv
import gzip
import json
from datetime import date, datetime, timezone
from io import TextIOWrapper
from time import sleep
from pathlib import Path
from urllib.request import urlopen

from fastapi.testclient import TestClient

from lab.main import create_app
from lab.market import SYMBOL
from lab.research_archive import ROOT, write_depth, write_depth_day


def import_tardis(day, pair, count):
    source = f"https://datasets.tardis.dev/v1/binance/book_snapshot_5/{day:%Y/%m/%d}/{pair}.csv.gz"
    first = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()) * 1000
    end = first + 86_400_000
    previous_minute = None
    with urlopen(source, timeout=15) as stream, gzip.GzipFile(fileobj=stream) as compressed:
        for row in csv.DictReader(TextIOWrapper(compressed, encoding="utf-8", newline="")):
            if row["exchange"] != "binance" or row["symbol"] != pair:
                raise ValueError("Источник архива или пара в строке не совпадает с запросом.")
            # Round availability up so conversion to milliseconds cannot expose a future message.
            observed = (int(row["local_timestamp"]) + 999) // 1000
            if not first <= observed < end:
                continue
            minute = observed // 60_000
            if minute == previous_minute:
                continue
            levels = {side: [[row[f"{side}[{index}].price"], row[f"{side}[{index}].amount"]]
                             for index in range(5) if row[f"{side}[{index}].price"] and row[f"{side}[{index}].amount"]]
                      for side in ("bids", "asks")}
            if not all(levels.values()):
                continue
            yield {"pair": pair, "source": source, "observed_ms": observed, **levels}
            previous_minute = minute
            count -= 1
            if count == 0:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--import-jsonl", type=Path)
    source.add_argument("--capture", nargs="+")
    source.add_argument("--tardis-day", type=date.fromisoformat, help="Public Binance Spot sample on the first UTC day of a month.")
    parser.add_argument("--pair", default="BTCUSDT", help="USDT pair for the Tardis sample.")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--full-day", action="store_true", help="Store minute samples from the selected Tardis day in one Parquet file.")
    args = parser.parse_args()
    if not 1 <= args.samples <= 1000 or not 5 <= args.seconds <= 300:
        parser.error("Choose 1–1000 observations, at intervals of 5–300 seconds.")
    if args.full_day and not args.tardis_day:
        parser.error("--full-day requires --tardis-day.")
    if args.tardis_day:
        if args.tardis_day.day != 1 or args.pair != args.pair.upper() or not SYMBOL.fullmatch(args.pair):
            parser.error("The public archive sample needs the first UTC day of a month and an uppercase USDT pair.")
        if args.full_day:
            rows = list(import_tardis(args.tardis_day, args.pair, 1440))
            write_depth_day(ROOT, args.tardis_day, rows)
            print(args.tardis_day, args.pair, len(rows), flush=True)
            return
        fetched = 0
        for snapshot in import_tardis(args.tardis_day, args.pair, args.samples):
            write_depth(ROOT, snapshot)
            print(snapshot["pair"], snapshot["observed_ms"], flush=True)
            fetched += 1
        if fetched == 0:
            parser.error("No valid snapshots returned for this archive day.")
        return
    if args.import_jsonl:
        count = 0
        with args.import_jsonl.open(encoding="utf-8-sig") as handle:
            for index, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    write_depth(ROOT, json.loads(line))
                except (KeyError, TypeError, ValueError) as error:
                    parser.error(f"JSONL line {index}: {error}")
                count += 1
        print(f"Processed {count} depth snapshots.")
        return
    pairs = args.capture
    if not 1 <= len(set(pairs)) == len(pairs) <= 8 or any(
        pair != pair.upper() or not SYMBOL.fullmatch(pair) for pair in pairs
    ):
        parser.error("Choose 1–8 distinct uppercase USDT pairs.")
    with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client:
        for sample in range(args.samples):
            for pair in pairs:
                depth = client.app.state.market.depth(pair)
                write_depth(ROOT, depth)
                print(pair, depth["observed_ms"], flush=True)
            if sample + 1 < args.samples:
                sleep(args.seconds)


if __name__ == "__main__":
    main()
