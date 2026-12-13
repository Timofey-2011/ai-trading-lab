"""Causal multi-timeframe features built from closed, UTC-aligned Binance candles."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from hashlib import sha256
from json import dumps

import numpy as np

from .execution import ExecutionCosts
from .market_day import Moscow, market_votes


TIMEFRAMES = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
ROLES = ("chart", "candles", "trend", "momentum", "volume")
WARMUP = 48 * 12
COUNT = 24 * 12
HORIZON = 12
EXIT_WAIT = 3
LOOKBACK = 96
FEATURES = (*ROLES, *(f"{name}_{feature}" for name in TIMEFRAMES for feature in ("return_3", "volatility_8")),
            "return_correlation", "regime", "log_quote_turnover")


@dataclass
class ResearchDay:
    setup: dict
    candles: dict
    votes: list
    features: np.ndarray
    entry_returns: np.ndarray
    exit_advantage: np.ndarray
    correlation: np.ndarray
    provenance: dict


def aggregate(bars, seconds):
    """Keep only complete UTC buckets, including when input contains gaps."""
    candles = []
    bucket = []
    for bar in bars:
        opened = bar["time"]
        if opened % seconds == 0:
            bucket = []
        if not bucket and opened % seconds != 0:
            continue
        if (bucket and opened != bucket[-1]["close_time"]) or not bar["closed"]:
            bucket = []
            continue
        bucket.append(bar)
        if bar["close_time"] - bucket[0]["time"] == seconds:
            candles.append({"time": bucket[0]["time"], "close_time": bar["close_time"],
                            "open": bucket[0]["open"], "high": max(row["high"] for row in bucket),
                            "low": min(row["low"] for row in bucket), "close": bar["close"],
                            "volume": sum(row["volume"] for row in bucket), "closed": True})
            bucket = []
    return candles


def returns_correlation(closes):
    returns = np.diff(np.log(closes), axis=0)
    if len(returns) < 2:
        return np.full((closes.shape[1], closes.shape[1]), np.nan)
    centered = returns - returns.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    norm_product = np.outer(norms, norms)
    return np.divide(centered.T @ centered, norm_product, where=norm_product > 0,
                     out=np.full_like(norm_product, np.nan)).clip(-1, 1)


def market_regime(closes):
    """Classify a trend using net displacement relative to the path travelled."""
    moves = np.diff(np.log(closes[-13:]))
    path = np.abs(moves).sum()
    efficiency = moves.sum() / path if path else 0
    return int(efficiency >= .35) - int(efficiency <= -.35)


def download_minutes(market, pair, first, end):
    bars, pages = [], []
    for start in range(first, end, 1000 * 60):
        stop = min(start + 1000 * 60, end)
        data = market.candles(pair, "1m", (stop - start) // 60, start, stop)
        rows = [bar for bar in data["candles"] if bar["closed"] and start <= bar["time"] < stop]
        if [bar["time"] for bar in rows] != list(range(start, stop, 60)) or any(
            bar["close_time"] - bar["time"] != 60 for bar in rows
        ):
            raise ValueError(f"{pair}: неполная минутная история в UTC-интервале {start}–{stop}.")
        bars.extend(rows)
        pages.append({"start": start, "end": stop, "fetched_at": data["fetched_at"], "stale": data["stale"]})
    return bars, pages


def load_minutes(market, day, pairs):
    if day >= datetime.now(Moscow).date():
        raise ValueError("Для исследования нужны завершившиеся дни.")
    start = int(datetime.combine(day, time(), Moscow).timestamp())
    first, end = start - WARMUP * 300, start + int(timedelta(days=1).total_seconds())
    with ThreadPoolExecutor(max_workers=4) as threads:
        results = list(threads.map(lambda pair: download_minutes(market, pair, first, end), pairs))
    return dict(zip(pairs, (rows for rows, _ in results), strict=True)), {
        "source": "binance-spot",
        "pages": dict(zip(pairs, (pages for _, pages in results), strict=True)),
    }


def forward_returns(opens, horizon, costs):
    """Entry next open, then exit after the full horizon on the same day."""
    outcome = np.full_like(opens, np.nan, dtype=float)
    if len(opens) > horizon + 1:
        outcome[:-horizon - 1] = opens[horizon + 1:] / opens[1:-horizon] * costs.return_factor() - 1
    return outcome


def prepare_day(day, minutes, provenance, costs, budget):
    start = int(datetime.combine(day, time(), Moscow).timestamp())
    grid = list(range(start - WARMUP * 300, start + COUNT * 300, 60))
    for pair, bars in minutes.items():
        if [bar["time"] for bar in bars] != grid or any(
            not bar["closed"] or bar["close_time"] != bar["time"] + 60 for bar in bars
        ):
            raise ValueError(f"{pair}: минутный снимок не соответствует полной сетке UTC.")
    frames = {pair: {key: bars if step == 60 else aggregate(bars, step) for key, step in TIMEFRAMES.items()}
              for pair, bars in minutes.items()}
    candles = {pair: pairs["5m"] for pair, pairs in frames.items()}
    pairs = list(candles)
    setup = {"day": day.isoformat(), "start": start, "count": COUNT,
             "budget": budget, "horizon": HORIZON, "interval": "5m", "warmup": WARMUP,
             "fee_bps": costs.fee_bps, "spread_bps": costs.spread_bps, "slippage_bps": costs.slippage_bps}
    if any(len(rows) != WARMUP + COUNT for rows in candles.values()):
        raise ValueError("Ожидался полный торговый день и 48 часов прогрева.")
    closes = np.array([[bar["close"] for bar in rows] for rows in candles.values()]).T
    opens = np.array([[bar["open"] for bar in rows[WARMUP:]] for rows in candles.values()]).T
    entry_returns = forward_returns(opens, HORIZON, costs)
    exit_advantage = np.full_like(entry_returns, np.nan)
    exit_advantage[:-EXIT_WAIT - 1] = opens[1:-EXIT_WAIT] / opens[EXIT_WAIT + 1:] - 1
    features = np.empty((COUNT, len(pairs), len(FEATURES)))
    frame_arrays = {pair: [(np.array([bar["close_time"] for bar in bars]),
                            np.log([bar["close"] for bar in bars])) for bars in resolutions.values()]
                    for pair, resolutions in frames.items()}
    history = []
    for cursor in range(COUNT):
        index = WARMUP + cursor
        correlation = returns_correlation(closes[index - 48:index + 1])
        votes = {}
        for column, pair in enumerate(pairs):
            recent = candles[pair][index - LOOKBACK + 1:index + 1]
            vote = market_votes(recent, "5m")
            votes[pair] = vote
            signs = [int(item["vote"] == "up") - int(item["vote"] == "down") for item in vote["specialists"]]
            close_time = recent[-1]["close_time"]
            temporal = []
            for times, logs in frame_arrays[pair]:
                stop = np.searchsorted(times, close_time, side="right")
                prices = logs[stop - 9:stop]
                temporal.extend((prices[-1] - prices[-4], np.std(np.diff(prices))))
            peers = np.delete(correlation[column], column)
            peers = peers[np.isfinite(peers)]
            turnover = np.mean([bar["close"] * bar["volume"] for bar in recent[-12:]])
            features[cursor, column] = [*signs, *temporal, peers.mean() if len(peers) else 0,
                                        market_regime(closes[:index + 1, column]), np.log1p(turnover)]
        history.append(votes)
    digest = sha256(dumps(minutes, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return ResearchDay(setup, candles, history, features, entry_returns, exit_advantage, correlation,
                       {**provenance, "minutes_sha256": digest})
