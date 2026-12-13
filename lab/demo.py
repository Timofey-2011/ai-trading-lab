from datetime import UTC, datetime
from functools import lru_cache

INTERVALS = {"5m": 1, "15m": 3, "30m": 6, "1h": 12, "4h": 48}
ASSETS = {
    "DEMO-B": {"name": "Демо Бета", "ticker": "B", "scale": 1.0},
    "DEMO-E": {"name": "Демо Эта", "ticker": "E", "scale": 0.051},
    "DEMO-S": {"name": "Демо Сигма", "ticker": "S", "scale": 0.0024},
}
START = int(datetime(2025, 1, 15, tzinfo=UTC).timestamp())
ANCHORS = (
    9640, 9600, 9620, 9510, 9470, 9490, 9445, 9565, 9515, 9575, 9675, 9760,
    9710, 9755, 9695, 9690, 9585, 9645, 9665, 9635, 9720, 9760, 9825, 9780,
    9870, 9865, 9950, 9890, 9925, 9830, 9870, 9930, 9995, 10110, 10020, 10085, 10040,
)
WAVE = (0, 17, -8, 24, 5, -12, 21, -19, 13, -10, 15, -6, 12, 9, -17, 18)


@lru_cache(maxsize=15)
def candles(asset: str, interval: str):
    """Interpolate a fixed fictional price path and aggregate the same base bars."""
    offset = list(ASSETS).index(asset)
    scale = ASSETS[asset]["scale"]
    previous = ANCHORS[0] * scale
    step = INTERVALS[interval]
    base = []
    for index in range(576):
        segment, part = divmod(index, 16)
        first, second = ANCHORS[segment:segment + 2]
        close = (first + (second - first) * (part + 1) / 16
                 + WAVE[(part + offset * 3) % 16]) * scale
        wiggle = (7 + index * 7 % 13) * scale
        base.append({
            "time": START + index * 300,
            "open": previous,
            "high": max(previous, close) + wiggle,
            "low": min(previous, close) - wiggle,
            "close": close,
            "volume": 12 + index * 37 % 52 + abs(close - previous) / scale,
        })
        previous = close

    aggregated = []
    for index in range(0, len(base), step):
        group = base[index:index + step]
        aggregated.append({
            "time": group[0]["time"],
            "open": group[0]["open"],
            "high": max(bar["high"] for bar in group),
            "low": min(bar["low"] for bar in group),
            "close": group[-1]["close"],
            "volume": sum(bar["volume"] for bar in group),
        })
    return aggregated
