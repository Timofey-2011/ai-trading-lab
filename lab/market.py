import re
from hashlib import sha256
from math import isfinite
from threading import Lock
from time import monotonic, time
from typing import Literal

import httpx

from .store import Store

SOURCE = "binance-spot"
BASE_URL = "https://data-api.binance.vision"
Interval = Literal["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
INTERVALS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}
SYMBOL = re.compile(r"[^\W_]{1,24}USDT")
FEATURED = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT")
NAMES = dict(zip(FEATURED, ("Bitcoin", "Ethereum", "Solana", "BNB", "XRP", "Cardano"), strict=True))


class MarketUnavailable(Exception):
    pass


class UnknownMarketAsset(Exception):
    pass


def parse_assets(document, _requested_at):
    assets = [
        {"id": item["symbol"], "name": NAMES.get(item["symbol"], item["baseAsset"]),
         "ticker": item["baseAsset"], "quote": "USDT"}
        for item in document["symbols"]
        if item["status"] == "TRADING" and item["quoteAsset"] == "USDT"
        and item.get("isSpotTradingAllowed") is True and SYMBOL.fullmatch(item["symbol"])
    ]
    order = {symbol: rank for rank, symbol in enumerate(FEATURED)}
    assets.sort(key=lambda item: (order.get(item["id"], len(order)), item["id"]))
    if not assets:
        raise ValueError("Empty Binance spot catalog")
    return {"assets": assets, "intervals": list(INTERVALS)}


def numeric(value):
    result = float(value)
    if not isfinite(result):
        raise ValueError("Non-finite exchange value")
    return result


def parse_candles(document, requested_at):
    bars = []
    for row in document:
        opened_at, close_at = int(row[0]), int(row[6])
        open_, high, low, close, volume = map(numeric, row[1:6])
        if (opened_at < 0 or opened_at % 1000 or close_at <= opened_at
                or not 0 < low <= min(open_, close) <= max(open_, close) <= high
                or volume < 0 or (bars and bars[-1]["time"] >= opened_at // 1000)):
            raise ValueError("Invalid Binance candle")
        bars.append({"time": opened_at // 1000, "close_time": (close_at + 1) // 1000,
                     "open": open_, "high": high, "low": low, "close": close, "volume": volume,
                     "closed": close_at < requested_at * 1000})
    return {"candles": bars}


def parse_flow_candles(document, requested_at):
    result = parse_candles(document, requested_at)
    for row, bar in zip(document, result["candles"], strict=True):
        total, taker_buy = map(numeric, (row[7], row[10]))
        if not 0 <= taker_buy <= total:
            raise ValueError("Invalid Binance taker volume")
        bar.update(quote_volume=total, taker_buy_quote_volume=taker_buy)
    return result


def parse_quote(document, _requested_at):
    price = numeric(document["lastPrice"])
    volume = numeric(document["volume"])
    as_of = int(document["closeTime"]) / 1000
    if price <= 0 or volume < 0 or as_of <= 0:
        raise ValueError("Invalid Binance ticker")
    return {"price": price, "change_percent": numeric(document["priceChangePercent"]),
            "volume_24h": volume, "as_of": as_of}


def parse_depth(document, _requested_at):
    levels = {side: [[numeric(price), numeric(size)] for price, size in document[side]] for side in ("bids", "asks")}
    if any(not rows or any(price <= 0 or size <= 0 for price, size in rows) for rows in levels.values()):
        raise ValueError("Invalid Binance order book levels")
    return {"update_id": int(document["lastUpdateId"]), **levels}


class Market:
    def __init__(self, store: Store, client: httpx.Client):
        self.store = store
        self.client = client
        self.locks = [Lock() for _ in range(16)]
        self.rate_lock = Lock()
        self.rate_limited_until = 0.0
        self.retry_after = {}

    def _fetch(self, key, path, params, ttl, parse):
        digest = sha256(key.encode()).digest()
        with self.locks[digest[0] % len(self.locks)]:
            snapshot = self.store.market_snapshot(key)
            now = time()
            if snapshot and 0 <= now - snapshot[0] < ttl:
                return self._response(snapshot)

            with self.rate_lock:
                retry = max(self.rate_limited_until, self.retry_after.get(key, 0))
            if monotonic() < retry:
                return self._stale(snapshot)

            started = monotonic()
            try:
                response = self.client.get(path, params=params)
                if response.status_code in (418, 429):
                    delay = response.headers.get("Retry-After", "")
                    seconds = min(int(delay), 86400) if delay.isascii() and delay.isdecimal() and len(delay) <= 6 else 60
                    with self.rate_lock:
                        self.rate_limited_until = max(self.rate_limited_until, monotonic() + max(seconds, 10))
                if response.status_code == 400 and response.json().get("code") == -1121:
                    raise UnknownMarketAsset
                response.raise_for_status()
                data = parse(response.json(), now)
            except UnknownMarketAsset:
                raise
            except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
                with self.rate_lock:
                    tick = monotonic()
                    self.retry_after = {name: due for name, due in self.retry_after.items() if due > tick}
                    if len(self.retry_after) < 256:
                        self.retry_after[key] = tick + 10
                return self._stale(snapshot)

            snapshot = time(), round((monotonic() - started) * 1000), data
            self.store.save_market_snapshot(key, *snapshot)
            return self._response(snapshot)

    @staticmethod
    def _response(snapshot, *, stale=False):
        fetched_at, latency_ms, payload = snapshot
        return {**payload, "source": SOURCE, "fetched_at": fetched_at,
                "age_seconds": round(max(0, time() - fetched_at), 1),
                "latency_ms": latency_ms, "stale": stale}

    def _stale(self, snapshot):
        if snapshot is None:
            raise MarketUnavailable("Binance недоступна, кеш для этого запроса отсутствует.")
        return self._response(snapshot, stale=True)

    def assets(self):
        return self._fetch("binance:assets", "/api/v3/exchangeInfo", {"symbolStatus": "TRADING"}, 900, parse_assets)

    def candles(self, asset: str, interval: Interval, limit: int, start: int | None, end: int | None,
                *, include_flow: bool = False):
        params = {"symbol": asset, "interval": interval, "limit": limit}
        if start is not None:
            params["startTime"] = start * 1000
        if end is not None:
            params["endTime"] = end * 1000 - 1
        key = f"binance:candles:{asset}:{interval}:{limit}:{start}:{end}"
        if include_flow:
            key += ":flow-v1"
        series = self._fetch(key, "/api/v3/klines", params, 8, parse_flow_candles if include_flow else parse_candles)
        return {**series, "asset": asset, "interval": interval}

    def quote(self, asset: str):
        snapshot = self._fetch(f"binance:quote:{asset}", "/api/v3/ticker/24hr", {"symbol": asset}, 8, parse_quote)
        return {**snapshot, "asset": asset, "quote": "USDT"}

    def depth(self, asset: str):
        snapshot = self._fetch(f"binance:depth:{asset}", "/api/v3/depth", {"symbol": asset, "limit": 100}, 0, parse_depth)
        if snapshot["stale"]:
            raise MarketUnavailable("Свежий снимок стакана недоступен.")
        return {key: snapshot[key] for key in ("update_id", "bids", "asks")} | {
            "pair": asset, "source": SOURCE, "observed_ms": int(snapshot["fetched_at"] * 1000),
        }
