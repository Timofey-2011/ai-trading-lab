"""Causal feature blocks and matched controls for the virtual entry experiment."""

from bisect import bisect_right
from itertools import combinations

import numpy as np

from .walk_forward import bootstrap_days


VOTE_NAMES = ("chart", "candles", "trend", "momentum", "volume")
BASE_FEATURES = (*VOTE_NAMES, "adx", "aggressive_sell_share")
CONTEXT_FEATURES = ("return_15m", "return_60m", "volatility_60m", "btc_return_60m",
                    "relative_btc_return_60m", "turnover_ratio_15m", "market_correlation_60m")
BOOK_FEATURES = ("book_spread_bps", "book_imbalance_10bps")
FEATURE_NAMES = (*BASE_FEATURES, *CONTEXT_FEATURES, *BOOK_FEATURES)


def market_context(candles, cursor, pair):
    """Return statistics ending at the already closed candle at cursor."""
    local = candles[pair][cursor - 12:cursor + 1]
    benchmark = candles["BTCUSDT"][cursor - 12:cursor + 1]
    closes = np.log([bar["close"] for bar in local])
    btc = np.log([bar["close"] for bar in benchmark])
    moves, btc_moves = np.diff(closes), np.diff(btc)
    volatility, btc_volatility = moves.std(), btc_moves.std()
    turnover = [bar["quote_volume"] for bar in local]
    average = np.mean(turnover)
    correlation = np.corrcoef(moves, btc_moves)[0, 1] if volatility > 0 and btc_volatility > 0 else 0
    own_return, btc_return = closes[-1] - closes[0], btc[-1] - btc[0]
    return [closes[-1] - closes[-4], own_return, volatility, btc_return, own_return - btc_return,
            np.mean(turnover[-3:]) / average if average > 0 else 0, correlation]


def book_asof(rows, timestamps, at, max_age_ms=60_000):
    index = bisect_right(timestamps, at) - 1
    if index < 0 or at - timestamps[index] > max_age_ms:
        return None
    row = rows[index]
    bid, ask = row["bids"][0][0], row["asks"][0][0]
    mid = (bid + ask) / 2
    buys = sum(price * units for price, units in row["bids"] if price >= mid * .999)
    sells = sum(price * units for price, units in row["asks"] if price <= mid * 1.001)
    return [10_000 * (ask - bid) / mid, (buys - sells) / (buys + sells) if buys + sells else 0]


def vote_correlations(features):
    scores = []
    for left, right in combinations(range(len(VOTE_NAMES)), 2):
        x, y = features[:, left], features[:, right]
        if x.std() > 0 and y.std() > 0:
            scores.append({"agents": [VOTE_NAMES[left], VOTE_NAMES[right]],
                           "correlation": float(np.corrcoef(x, y)[0, 1])})
    return sorted(scores, key=lambda row: abs(row["correlation"]), reverse=True)


def merge_votes(features, columns):
    """Replace two positively correlated signed votes with their average."""
    if columns is None:
        return features
    left, right = columns
    combined = features.copy()
    combined[:, left] = features[:, [left, right]].mean(axis=1)
    return np.delete(combined, right, axis=1)


def summarize_entries(rows):
    net = [row["net_cents"] for row in rows]
    trades = sum(row["trades"] for row in rows)
    wins = sum(row["wins"] for row in rows)
    return {"days": len(rows), "trades": trades, "wins": wins, "win_rate": wins / trades if trades else None,
            "net_cents": sum(net), "gross_cents": sum(row["gross_cents"] for row in rows),
            "fees_cents": sum(row["fees_cents"] for row in rows), "friction_cents": sum(row["friction_cents"] for row in rows),
            "positive_days": sum(value > 0 for value in net),
            "mean_win_cents": sum(row["win_sum_cents"] for row in rows) / wins if wins else None,
            "mean_loss_cents": (sum(row["loss_sum_cents"] for row in rows) / sum(row["losses"] for row in rows)
                                if any(row["losses"] for row in rows) else None),
            "mean_day_ci95_cents": bootstrap_days(net)}
