from dataclasses import dataclass
from statistics import median

RADIUS = 2


@dataclass(frozen=True)
class Pivot:
    index: int
    price: float
    side: int


def interpolate(line: tuple[Pivot, Pivot], index: int):
    a, b = line
    return a.price + (b.price - a.price) * (index - a.index) / (b.index - a.index)


@dataclass(frozen=True)
class Shape:
    kind: str
    pivots: tuple[Pivot, ...]
    lines: tuple[tuple[Pivot, ...], ...]
    upper: tuple[Pivot, Pivot] | None = None
    lower: tuple[Pivot, Pivot] | None = None
    direction: int = 0

    @property
    def key(self):
        return self.kind, self.pivots[0].index, self.pivots[-1].index

    def breakout(self, index: int, close: float, previous_close: float, margin: float):
        upper = self.upper
        lower = self.lower
        if upper and lower and interpolate(upper, index) <= interpolate(lower, index):
            return 0
        if self.direction >= 0 and upper and close > interpolate(upper, index) + margin:
            if previous_close <= interpolate(upper, index - 1) + margin:
                return 1
        if self.direction <= 0 and lower and close < interpolate(lower, index) - margin:
            if previous_close >= interpolate(lower, index - 1) - margin:
                return -1
        return 0


def pivot_at(bars, index):
    bar = bars[index]
    neighbors = (*bars[index - RADIUS:index], *bars[index + 1:index + RADIUS + 1])
    upper = all(bar["high"] > other["high"] for other in neighbors)
    lower = all(bar["low"] < other["low"] for other in neighbors)
    if upper == lower:
        return None
    return Pivot(index, bar["high"] if upper else bar["low"], 1 if upper else -1)


def reversal(group: tuple[Pivot, ...], minimum: float):
    extremes, middle = group[::2], group[1::2]
    side = extremes[0].side
    depth = min(side * point.price for point in (extremes[0], extremes[-1])) - max(side * point.price for point in middle)
    if depth < minimum or abs(extremes[0].price - extremes[-1].price) > depth * .25:
        return None

    if len(extremes) == 2:
        kind = "double_top" if side == 1 else "double_bottom"
        level = middle[0].price
        neck = Pivot(group[0].index, level, -side), Pivot(group[-1].index, level, -side)
    else:
        shoulder = max(side * point.price for point in (extremes[0], extremes[-1]))
        head = side * extremes[1].price - shoulder
        if head >= depth * .30:
            kind = "head_shoulders" if side == 1 else "inverse_head_shoulders"
        elif max(point.price for point in extremes) - min(point.price for point in extremes) <= depth * .25:
            kind = "triple_top" if side == 1 else "triple_bottom"
        else:
            return None
        if abs(middle[0].price - middle[1].price) > depth * .40:
            return None
        neck = middle[0], middle[1]

    start, end = group[0].index, group[-1].index
    neckline = tuple(Pivot(i, interpolate(neck, i), -side) for i in (start, end))
    return Shape(kind, group, (group, neckline), upper=neck if side == -1 else None,
                 lower=neck if side == 1 else None)


def boundaries(group: tuple[Pivot, ...], minimum: float):
    highs = tuple(point for point in group if point.side == 1)
    lows = tuple(point for point in group if point.side == -1)
    upper, lower = (highs[0], highs[-1]), (lows[0], lows[-1])
    start, end = group[0].index, group[-1].index
    first = interpolate(upper, start) - interpolate(lower, start)
    last = interpolate(upper, end) - interpolate(lower, end)
    if min(first, last) <= 0 or max(first, last) < minimum:
        return None
    tolerance = max(first, last) * .17
    for points, line in ((highs, upper), (lows, lower)):
        if any(abs(point.price - interpolate(line, point.index)) > tolerance for point in points):
            return None
    return upper, lower, first, last


def channel(group: tuple[Pivot, ...], previous: Pivot | None, minimum: float):
    bounds = boundaries(group, minimum)
    if bounds is None:
        return None
    upper, lower, first, last = bounds
    start, end = group[0].index, group[-1].index
    top = (interpolate(upper, end) - interpolate(upper, start)) / first
    bottom = (interpolate(lower, end) - interpolate(lower, start)) / first
    width = last / first
    pole = group[0].price - previous.price if previous else 0
    impulse = (
        previous is not None and start - previous.index <= 2 * (end - start)
        and abs(pole) >= 1.8 * max(first, last)
        and all((group[0].price - point.price) * (1 if pole > 0 else -1) <= abs(pole) * .65 for point in group)
    )
    if top < -.12 and bottom > .12 and width <= .72:
        kind = "pennant" if impulse else "symmetrical_triangle"
        direction = group[0].side if impulse else 0
    elif impulse and .75 <= width <= 1.25 and abs(top - bottom) <= .25 and (
        top * pole < 0 and bottom * pole < 0 and min(abs(top), abs(bottom)) >= .12
    ):
        kind, direction = "flag", group[0].side
    elif top > .12 and bottom < -.12 and width >= 1.35:
        kind, direction = "expanding_triangle", 0
    elif width <= .72:
        if abs(top) <= .12 and bottom > .12:
            kind, direction = "ascending_triangle", 1
        elif abs(bottom) <= .12 and top < -.12:
            kind, direction = "descending_triangle", -1
        elif top > .12 and bottom > .12:
            kind, direction = "rising_wedge", -1
        elif top < -.12 and bottom < -.12:
            kind, direction = "falling_wedge", 1
        else:
            return None
    else:
        return None
    lines = (upper, lower)
    if kind in {"flag", "pennant"} and previous is not None:
        lines += ((previous, group[0]),)
    return Shape(kind, group, lines, upper=upper, lower=lower, direction=direction)


def diamond(group: tuple[Pivot, ...], minimum: float):
    left = boundaries(group[:6], minimum)
    right = boundaries(group[-6:], minimum)
    if left is None or right is None:
        return None
    left_upper, left_lower, left_start, left_end = left
    right_upper, right_lower, right_start, right_end = right
    if (left_end < left_start * 1.35 or right_end > right_start * .72
            or left_upper[1].price <= left_upper[0].price or left_lower[1].price >= left_lower[0].price
            or right_upper[1].price >= right_upper[0].price or right_lower[1].price <= right_lower[0].price):
        return None
    return Shape("diamond", group, (left_upper, left_lower, right_upper, right_lower),
                 upper=right_upper, lower=right_lower)


def shapes_at(pivots: list[Pivot], minimum: float):
    hits = []
    for size in (3, 5, 6, 10):
        if len(pivots) < size:
            continue
        group = tuple(pivots[-size:])
        span = group[-1].index - group[0].index
        if not (size <= span <= 120):
            continue
        if size in (3, 5):
            hit = reversal(group, minimum)
        elif size == 6:
            previous = pivots[-7] if len(pivots) > 6 else None
            hit = channel(group, previous, minimum)
        else:
            hit = diamond(group, minimum)
        if hit:
            hits.append(hit)
    return hits


def scan_geometry(bars):
    pivots: list[Pivot] = []
    candidates: dict[tuple, tuple[Shape, float, int]] = {}
    for index in range(2 * RADIUS, len(bars)):
        confirmed = pivot_at(bars, index - RADIUS)
        if confirmed and (not pivots or confirmed.side != pivots[-1].side
                          or confirmed.side * confirmed.price > pivots[-1].side * pivots[-1].price):
            if pivots and confirmed.side == pivots[-1].side:
                superseded = pivots.pop()
                candidates = {key: value for key, value in candidates.items() if key[-1] != superseded.index}
            pivots.append(confirmed)
            pivots = pivots[-11:]
            typical = median(bar["high"] - bar["low"] for bar in bars[max(0, index - 19):index + 1])
            minimum = max(1.25 * typical, confirmed.price * .0005)
            for shape in shapes_at(pivots, minimum):
                length = shape.pivots[-1].index - shape.pivots[0].index
                margin = max(typical * .08, confirmed.price * .00005)
                candidates[shape.key] = shape, margin, index + min(28, max(5, length // 2))
        for key, (shape, margin, expiry) in tuple(candidates.items()):
            if index > expiry:
                del candidates[key]
                continue
            direction = shape.breakout(index, bars[index]["close"], bars[index - 1]["close"], margin)
            if direction:
                del candidates[key]
                yield shape, index, direction
