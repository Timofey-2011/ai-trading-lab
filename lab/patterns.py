from itertools import chain

import numpy as np
import talib

from .pattern_geometry import scan_geometry

PATTERN_VERSION = 1
MIN_CANDLE_SCAN = 2
TA_PATTERNS = {
    "CDLDOJI": ("doji", "Доджи"),
    "CDLDRAGONFLYDOJI": ("dragonfly_doji", "Доджи-стрекоза"),
    "CDLGRAVESTONEDOJI": ("gravestone_doji", "Доджи-надгробие"),
    "CDLSPINNINGTOP": ("spinning_top", "Волчок"),
    "CDLENGULFING": ("engulfing", "Поглощение"),
    "CDLHAMMER": ("hammer", "Молот"),
    "CDLINVERTEDHAMMER": ("inverted_hammer", "Перевёрнутый молот"),
    "CDLHANGINGMAN": ("hanging_man", "Повешенный"),
    "CDLSHOOTINGSTAR": ("shooting_star", "Падающая звезда"),
    "CDLHARAMI": ("harami", "Харами"),
    "CDLPIERCING": ("piercing", "Просвет в облаках"),
    "CDLDARKCLOUDCOVER": ("dark_cloud", "Завеса из тёмных облаков"),
    "CDLMORNINGSTAR": ("morning_star", "Утренняя звезда"),
    "CDLEVENINGSTAR": ("evening_star", "Вечерняя звезда"),
    "CDL3WHITESOLDIERS": ("three_soldiers", "Три белых солдата"),
    "CDL3BLACKCROWS": ("three_crows", "Три чёрные вороны"),
}
NEUTRAL = {"doji", "dragonfly_doji", "gravestone_doji", "spinning_top"}
GEOMETRY_LABELS = {
    "double_top": "Двойная вершина", "double_bottom": "Двойное дно",
    "triple_top": "Тройная вершина", "triple_bottom": "Тройное дно",
    "head_shoulders": "Голова и плечи", "inverse_head_shoulders": "Перевёрнутая голова и плечи",
    "rising_wedge": "Восходящий клин", "falling_wedge": "Нисходящий клин",
    "ascending_triangle": "Восходящий треугольник", "descending_triangle": "Нисходящий треугольник",
    "symmetrical_triangle": "Симметричный треугольник", "expanding_triangle": "Расширяющийся треугольник",
    "flag": "Флаг", "pennant": "Вымпел", "diamond": "Бриллиант",
}


def candle_segments(bars, step: int):
    """Use closed, equally spaced runs. A gap resets every lookback window."""
    segment = []
    for bar in bars:
        if not bar.get("closed", True) or (segment and int(bar["time"]) - int(segment[-1]["time"]) != step):
            if segment:
                yield segment
                segment = []
        if bar.get("closed", True):
            segment.append(bar)
    if segment:
        yield segment


def detection(kind, name, category, direction, bar, start, step, lines=()):
    return {
        "id": f"{kind}:{start}:{bar['time']}", "kind": kind, "name": name, "category": category,
        "direction": "up" if direction > 0 else "down" if direction < 0 else "neutral",
        "start_time": start, "bar_time": bar["time"], "confirmed_at": bar.get("close_time", bar["time"] + step),
        "lines": lines,
    }


def candlesticks(bars, step):
    if len(bars) < MIN_CANDLE_SCAN:
        return
    prices = [
        np.array([bar[key] for bar in bars], dtype=np.float64) for key in ("open", "high", "low", "close")
    ]
    for function, (kind, name) in TA_PATTERNS.items():
        matches = getattr(talib, function)(*prices)
        for index in np.flatnonzero(matches):
            bar = bars[index]
            direction = 0 if kind in NEUTRAL else int(matches[index])
            yield detection(kind, name, "candle", direction, bar, bar["time"], step)


def chart_patterns(bars, step):
    for shape, index, direction in scan_geometry(bars):
        lines = [[{"time": bars[point.index]["time"], "value": point.price} for point in line] for line in shape.lines]
        start = min(point["time"] for line in lines for point in line)
        yield detection(shape.kind, GEOMETRY_LABELS[shape.kind], "chart", direction, bars[index], start, step, lines)


def analyze_patterns(bars, step):
    matches = [
        hit
        for segment in candle_segments(bars, step)
        for hit in chain(chart_patterns(segment, step), candlesticks(segment, step))
    ]
    matches.sort(key=lambda hit: (hit["bar_time"], hit["id"]), reverse=True)
    return {"version": PATTERN_VERSION, "items": matches}
