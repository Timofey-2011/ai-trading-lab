"""Download public USD-M execution, mark and funding history for the carry study."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time

import httpx

from lab.market import numeric, parse_candles
from lab.trend_research import HOUR
from scripts.evaluate_futures_direction import ORIGIN
from scripts.evaluate_slow_trend import PAIRS, TEST, VALIDATION, timestamp
from scripts.evaluate_walk_forward import save_report


PATH = Path(".local/carry-futures-hourly.json")


def funding_mark(row, hourly_opens, allow_estimate):
    if row.get("markPrice") not in (None, ""):
        return {"mark": numeric(row["markPrice"])}
    at = int(row["fundingTime"])
    hour, offset = divmod(at, HOUR * 1000)
    if not allow_estimate or offset >= 60_000 or hour * HOUR not in hourly_opens:
        raise ValueError(f"No settlement mark available for funding event at {at}")
    return {"mark": hourly_opens[hour * HOUR], "mark_source": "hourly-mark-open-estimate"}


def fetch(path=PATH, *, first=timestamp(VALIDATION[0][0]) - 14 * 24 * HOUR,
          end=timestamp(TEST[-1][-1]), allow_estimate=False, pairs=PAIRS):
    expected = list(range(first, end, HOUR))
    if path.exists():
        archive = json.loads(path.read_text(encoding="utf-8"))
    else:
        with httpx.Client(base_url=ORIGIN, timeout=16, follow_redirects=True,
                          transport=httpx.HTTPTransport(retries=2)) as client:
            def public(endpoint, params):
                response = client.get(endpoint, params=params)
                response.raise_for_status()
                return response.json()

            def download(pair):
                trades, marks, funding = [], [], []
                mark_opens = {}
                for start in range(first, end, 1000 * HOUR):
                    stop = min(start + 1000 * HOUR, end)
                    params = {"symbol": pair, "interval": "1h", "startTime": start * 1000,
                              "endTime": stop * 1000 - 1, "limit": (stop - start) // HOUR}
                    rows = public("/fapi/v1/klines", params)
                    trades.extend(parse_candles(rows, time())["candles"])
                    mark_rows = public("/fapi/v1/markPriceKlines", params)
                    mark_opens.update((int(row[0]) // 1000, numeric(row[1])) for row in mark_rows)
                    marks.extend({"time": int(row[0]) // 1000, "high": numeric(row[2]), "close": numeric(row[4])}
                                 for row in mark_rows)
                cursor = first * 1000
                while cursor < end * 1000:
                    rows = public("/fapi/v1/fundingRate", {"symbol": pair, "startTime": cursor,
                                                          "endTime": end * 1000 - 1, "limit": 1000})
                    if not rows:
                        break
                    funding.extend({"time_ms": int(row["fundingTime"]), "rate": numeric(row["fundingRate"]),
                                    **funding_mark(row, mark_opens, allow_estimate)} for row in rows)
                    cursor = funding[-1]["time_ms"] + 1
                print("downloaded", pair, len(trades), len(marks), len(funding), flush=True)
                return pair, {"trades": trades, "marks": marks, "funding": funding}

            with ThreadPoolExecutor(max_workers=3) as threads:
                data = dict(threads.map(download, pairs))
        archive = {"source": "binance-usdm-perpetual", "origin": ORIGIN, "retrieved_at": int(time()), "pairs": data}
    if archive["source"] != "binance-usdm-perpetual" or tuple(archive["pairs"]) != pairs:
        raise ValueError("Unexpected futures data source or pair list.")
    for pair, series in archive["pairs"].items():
        funding = [row["time_ms"] for row in series["funding"]]
        if ([row["time"] for row in series["trades"]] != expected or [row["time"] for row in series["marks"]] != expected
                or any(not row["closed"] or row["close_time"] != row["time"] + HOUR for row in series["trades"])
                or any(not 0 < row["close"] <= row["high"] for row in series["marks"])
                or not funding or funding != sorted(set(funding))
                or not first * 1000 <= funding[0] <= (first + 12 * HOUR) * 1000
                or not (end - 12 * HOUR) * 1000 <= funding[-1] < end * 1000
                or any(later - earlier > 12 * HOUR * 1000 for earlier, later in zip(funding, funding[1:]))
                or any(row["mark"] <= 0 or (row.get("mark_source") and not allow_estimate)
                       for row in series["funding"])):
            raise ValueError(f"{pair}: gaps or invalid values in public futures history.")
    if not path.exists():
        save_report(archive, path)
    return archive


if __name__ == "__main__":
    fetch()
