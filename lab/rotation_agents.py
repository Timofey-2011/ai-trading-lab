"""Coordinated specialists for the original weekly, unlevered spot rotation."""

from dataclasses import dataclass
from math import log

from .daily_rotation import Rotation, eligible_momentum


BASE = Rotation(42, 50, 7)


@dataclass(frozen=True)
class Agents:
    persistence: bool = False
    breadth: bool = False
    sizing: bool = False
    early_exit: bool = False


def weekly_view(candles, index, rule=BASE):
    momentum = eligible_momentum(candles, index, rule)
    views = {}
    for pair, score in momentum.items():
        bars = candles[pair]
        weekly = [bars[index-1-offset]["close"] for offset in range(0, rule.momentum_days + 1, 7)]
        up_weeks = sum(new > old for new, old in zip(weekly, weekly[1:]))
        # A late price jump alone contributes no return to the persistence rank.
        prior_gain = log(weekly[1] / weekly[-1])
        views[pair] = {"momentum": score, "up_weeks": up_weeks,
                       "persistence_score": prior_gain * (up_weeks / (len(weekly) - 1)) if prior_gain > 0 else prior_gain}
    return views


def coordinate(candles, start, stop, agents, rule=BASE):
    if rule.momentum_days < 14 or rule.momentum_days % 7 or rule.review_days < 1:
        raise ValueError("Rotation agents require whole weeks of momentum and a positive review interval")
    if start < max(rule.average_days, rule.momentum_days + 1) or stop - start < 2:
        raise ValueError("Insufficient warm-up or replay length")
    held, fraction = None, 0.0
    targets, fractions, decisions = [], [], []
    for i in range(start, stop):
        previous = held
        review = (i - start) % rule.review_days == 0
        signal = {}
        if i == stop - 1:
            held, action = None, "period_end"
        elif agents.early_exit and held and candles[held][i-1]["close"] < min(
                b["close"] for b in candles[held][i-21:i-1]):
            held, action = None, "channel_exit"
        elif review:
            views = weekly_view(candles, i, rule)
            metric = "persistence_score" if agents.persistence else "momentum"
            leader = max(sorted(views), key=lambda p: views[p][metric]) if views else None
            veto = agents.breadth and len(views) < 2
            held = None if veto else leader
            if held and held != previous:
                weak = len(views) < 2 or views[held]["up_weeks"] * 3 < 2 * (rule.momentum_days // 7)
                fraction = 0.5 if agents.sizing and weak else 1.0
            action = "breadth_veto" if veto and leader else "review"
            signal = {"eligible": views, "proposed": leader}
        else:
            action = "hold"
        if held is None:
            fraction = 0.0
        if action != "hold":
            decisions.append({"open_utc": next(iter(candles.values()))[i]["time"], "action": action,
                              "target": held, "active_fraction": fraction, **signal})
        targets.append(held)
        fractions.append(fraction)
    return targets, fractions, decisions
