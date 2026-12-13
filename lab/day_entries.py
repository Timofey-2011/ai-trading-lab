from typing import Literal


EntryPolicy = Literal["entry_rebound", "entry_continuation", "entry_breakout"]
ENTRY_HORIZON = 12
ENTRY_LABELS = {
    "entry_rebound": "Отскок после снижения",
    "entry_continuation": "Продолжение после паузы",
    "entry_breakout": "Выход из бокового диапазона",
}


def entry_signal(bars, policy: EntryPolicy):
    """Evaluate an entry rule on the latest closed candle and its history."""
    if len(bars) < 14:
        return False
    previous = bars[-14:-1]
    current = bars[-1]["close"]
    volatility = sum(max(bar["high"], earlier["close"]) - min(bar["low"], earlier["close"])
                     for earlier, bar in zip(previous, previous[1:])) / 12
    if volatility <= 0:
        return False
    last = previous[-1]
    if policy == "entry_rebound":
        decline = previous[-5]["close"] - last["close"]
        return decline >= 1.2 * volatility and current > last["high"]
    if policy == "entry_continuation":
        impulse = previous[-4]["close"] - previous[-8]["close"]
        pullback = max(bar["high"] for bar in previous[-4:]) - last["close"]
        return (impulse >= 1.5 * volatility and 0.3 * volatility <= pullback <= 1.3 * volatility
                and current > max(bar["high"] for bar in previous[-2:]))
    if policy == "entry_breakout":
        high = max(bar["high"] for bar in previous[-12:])
        low = min(bar["low"] for bar in previous[-12:])
        return high - low <= 4 * volatility and current > high + 0.1 * volatility
    raise ValueError(f"Unknown entry policy: {policy}")
