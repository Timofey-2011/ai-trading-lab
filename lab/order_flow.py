"""Aggressor volume from completed spot candles."""

FLOW_BARS = 3
MIN_SELL_SHARE = .575


def taker_sell_share(volumes):
    rows = tuple(volumes)
    total = sum(volume for volume, _ in rows)
    buys = sum(buy for _, buy in rows)
    return (total - buys) / total if total else None
