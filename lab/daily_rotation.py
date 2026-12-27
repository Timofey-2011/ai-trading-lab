"""Unlevered daily spot rotation in a separate virtual portfolio."""

from dataclasses import dataclass
from datetime import UTC, datetime
from math import fsum


DAY = 86400
ACTIVE_SHARE = 0.60


@dataclass(frozen=True)
class Rotation:
    momentum_days: int
    average_days: int
    review_days: int


def eligible_momentum(candles, index, rule):
    scores = {}
    for pair, bars in candles.items():
        close = bars[index - 1]["close"]
        momentum = close / bars[index - 1 - rule.momentum_days]["close"] - 1
        mean = fsum(bar["close"] for bar in bars[index - rule.average_days:index]) / rule.average_days
        if close > mean and momentum > 0:
            scores[pair] = momentum
    return scores


def rotation_targets(candles, start, stop, rule):
    """Target for each open, using information through the previous UTC close."""
    if start < max(rule.momentum_days + 1, rule.average_days) or stop - start < 2:
        raise ValueError("Insufficient warm-up or replay length")
    target = None
    targets = []
    for index in range(start, stop - 1):
        if (index - start) % rule.review_days == 0:
            scores = eligible_momentum(candles, index, rule)
            target = max(sorted(scores), key=scores.get) if scores else None
        targets.append(target)
    return [*targets, None]  # Scheduled liquidation on the final open.


def replay(candles, start, targets, costs, budget, share=ACTIVE_SHARE, *, entry_fractions=None, monthly_goal_pct=None):
    """Trade one sleeve, leave the reserve in cash, and mark equity at opens and closes."""
    reserve = budget * (1 - share)
    cash, units, held = budget * share, 0.0, None
    fee, edge = float(costs.fee_rate), float(costs.edge)
    fees = friction = 0.0
    peak, drawdown = float(budget), 0.0
    equity, trades = [], []
    if not targets or targets[-1] is not None:
        raise ValueError("Replay must end in cash")
    if monthly_goal_pct is not None and monthly_goal_pct <= 0:
        raise ValueError("Monthly gain threshold must be positive")
    calendar = next(iter(candles.values()))
    current_month = None
    locked = False

    def mark(value):
        nonlocal peak, drawdown
        peak = max(peak, value)
        drawdown = max(drawdown, 100 * (1 - value / peak))

    for index, target in enumerate(targets, start):
        if monthly_goal_pct is not None:
            month = datetime.fromtimestamp(calendar[index]["time"], UTC).date().replace(day=1)
            previous_close = equity[-1] if equity else budget
            if month != current_month:
                current_month, opening_equity, locked = month, previous_close, False
            elif previous_close >= opening_equity * (1 + monthly_goal_pct / 100):
                locked = True
            if locked:
                target = None
        if held != target:
            if held is not None:
                bar = candles[held][index]
                proceeds = units * bar["open"] * (1 - edge)
                sale_cash = proceeds * (1 - fee)
                cash += sale_cash
                fees += proceeds * fee
                friction += units * bar["open"] * edge
                trades[-1].update(exit_utc=bar["time"], net_cents=sale_cash - entry_cash)
                units = 0.0
            if target is not None:
                bar = candles[target][index]
                fraction = 1 if entry_fractions is None else entry_fractions[index - start]
                if not 0 < fraction <= 1:
                    raise ValueError("Invalid fraction of available cash")
                entry_cash = cash * fraction
                units = entry_cash / (bar["open"] * (1 + edge) * (1 + fee))
                fees += units * bar["open"] * (1 + edge) * fee
                friction += units * bar["open"] * edge
                trades.append({"pair": target, "entry_utc": bar["time"]})
                cash -= entry_cash
            held = target
        marked = reserve + cash
        if held is not None:
            bar = candles[held][index]
            mark(marked + units * bar["open"])
            marked += units * bar["close"]
        mark(marked)
        equity.append(marked)
    return {"net_cents": round(equity[-1] - budget, 2), "return_pct": 100 * (equity[-1] / budget - 1),
            "drawdown_pct": drawdown, "trades": len(trades), "wins": sum(t["net_cents"] > 0 for t in trades),
            "fees_cents": fees, "friction_cents": friction, "trade_log": trades, "equity_cents": equity}
