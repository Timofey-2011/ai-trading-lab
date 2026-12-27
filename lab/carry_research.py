"""Replay a fully collateralized, delta-hedged spot and perpetual portfolio."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isclose

import numpy as np

from .execution import ExecutionCosts
from .trend_research import BLOCK, HOUR
from .walk_forward import bootstrap_days


SPOT = ExecutionCosts(10, 4, 3)
PERPETUAL = ExecutionCosts(5, 4, 3)
STRESS_SPOT = ExecutionCosts(10, 8, 6)
STRESS_PERPETUAL = ExecutionCosts(8, 8, 6)
ENTRY_FRACTION = .15
FUTURES_BUFFER = .10


@dataclass(frozen=True)
class CarryRule:
    lookback_days: int
    hold_days: int


@dataclass(frozen=True)
class BasisRule:
    hold_hours: int
    excess_bps: int


@dataclass
class Hedge:
    units: float
    spot: float
    future: float
    spot_ref: float
    future_ref: float
    margin: float
    entry_fee: float
    expiry: int
    funding: float = 0


def rebalance_signal(rates, times, cumulative, at, spot_close, future_close, rule):
    """Use published funding strictly before the simulated entry timestamp."""
    end = bisect_left(times, at * 1000)
    boundary = (at - rule.lookback_days * 24 * HOUR) * 1000
    if end == 0 or times[0] > boundary + 8 * HOUR * 1000:
        return False
    first = bisect_left(times, boundary)
    if end - first < rule.lookback_days * 2:
        return False
    carried = (cumulative[end] - cumulative[first]) * rule.hold_days / rule.lookback_days
    basis = future_close / spot_close - 1
    forecast = carried + min(basis, 0)
    cost = 2 * float(SPOT.fee_rate + SPOT.edge + PERPETUAL.fee_rate + PERPETUAL.edge)
    return forecast >= cost + .001 and rates[end - 1]["rate"] >= 0


def position_value(hedge, spot_mark, future_mark):
    return hedge.units * (spot_mark + hedge.future - future_mark) + hedge.margin + hedge.funding


def settle(hedge, spot_ref, future_ref, spot_costs, future_costs):
    spot_close = spot_ref * (1 - float(spot_costs.edge))
    future_close = future_ref * (1 + float(future_costs.edge))
    exit_fee = hedge.units * (spot_close * float(spot_costs.fee_rate) + future_close * float(future_costs.fee_rate))
    gross = hedge.units * (spot_ref - hedge.spot_ref + hedge.future_ref - future_ref)
    friction = hedge.units * (hedge.spot - hedge.spot_ref + hedge.future_ref - hedge.future
                              + spot_ref - spot_close + future_close - future_ref)
    fees = hedge.entry_fee + exit_fee
    net = gross + hedge.funding - fees - friction
    spot_net = hedge.units * (spot_close - hedge.spot
                              - (hedge.spot + spot_close) * float(spot_costs.fee_rate))
    short_net = hedge.units * (hedge.future - future_close
                               - (hedge.future + future_close) * float(future_costs.fee_rate)) + hedge.funding
    assert isclose(net, spot_net + short_net, abs_tol=1e-6)
    return (position_value(hedge, spot_close, future_close) - exit_fee,
            (net, gross, hedge.funding, fees, friction, spot_net, short_net))


def open_hedge(spot_ref, future_ref, limit, cash, expiry, spot_costs, future_costs):
    spot = spot_ref * (1 + float(spot_costs.edge))
    future = future_ref * (1 - float(future_costs.edge))
    fee_per_unit = spot * float(spot_costs.fee_rate) + future * float(future_costs.fee_rate)
    units = min(limit / max(spot, future_ref), cash / (spot + future_ref + fee_per_unit))
    hedge = Hedge(units, spot, future, spot_ref, future_ref, units * future_ref, units * fee_per_unit, expiry)
    return hedge, units * spot + hedge.margin + hedge.entry_fee


def simulate(spot, futures, rule, budget, *, stress=False, allocations=None, basis_rule=None):
    """Evaluate equal units on both legs with separate cash collateral for the short."""
    spot_costs, future_costs = (STRESS_SPOT, STRESS_PERPETUAL) if stress else (SPOT, PERPETUAL)
    hair = .75 if stress else 1.0
    pairs = tuple(spot)
    if allocations is None:
        allocations = dict.fromkeys(pairs, ENTRY_FRACTION)
    if (set(allocations) != set(pairs) or any(not 0 <= weight <= .5 for weight in allocations.values())
            or sum(allocations.values()) > .5 + 1e-12):
        raise ValueError("Collateralized hedge weights must cover the selected pairs and total at most 50%.")
    count = len(spot[pairs[0]]) - 1
    if rule is not None and basis_rule is not None:
        raise ValueError("Choose either a funding rule or a basis rule")
    history = {pair: futures[pair]["funding"] for pair in pairs}
    times = {pair: [row["time_ms"] for row in rates] for pair, rates in history.items()}
    cumulative = {pair: np.r_[0, np.cumsum([row["rate"] for row in rates])] for pair, rates in history.items()}
    open_positions, outcomes = {}, []
    cash = peak = previous = equity = float(budget)
    drawdown = 0.0
    marks, forced, events = [], 0, 0
    horizon = basis_rule.hold_hours if basis_rule else rule.hold_days * 24 if rule else count - 1
    roundtrip = 2*float(spot_costs.fee_rate+spot_costs.edge+future_costs.fee_rate+future_costs.edge)

    for index in range(1, count + 1):
        at = spot[pairs[0]][index]["time"]
        for pair in pairs:
            bars, contracts = spot[pair], futures[pair]["trades"]
            spot_open, future_open = bars[index]["open"], contracts[index]["open"]
            observed_basis = contracts[index-1]["close"]/bars[index-1]["close"]-1
            closed = False
            if pair in open_positions:
                hedge = open_positions[pair]
                start = bisect_right(times[pair], (at - HOUR) * 1000)
                end = bisect_right(times[pair], at * 1000)
                for payment in history[pair][start:end]:
                    rate = payment["rate"]
                    hedge.funding += hedge.units * payment["mark"] * (rate * hair if rate > 0 else rate)
                    events += 1
                converged = basis_rule is not None and observed_basis <= .0005
                widened = basis_rule is not None and observed_basis >= 2*(hedge.future_ref/hedge.spot_ref-1)+.005
                if index == hedge.expiry or converged or widened:
                    proceeds, result = settle(hedge, spot_open, future_open, spot_costs, future_costs)
                    cash += proceeds
                    outcomes.append(result)
                    del open_positions[pair]
                    closed = True
            if allocations[pair] > 0 and pair not in open_positions and not (basis_rule and closed) and index + horizon <= count and cash > 0:
                entry = index == 1 if rule is None else (
                    (at // HOUR) % 24 == 0 and rebalance_signal(history[pair], times[pair], cumulative[pair], at,
                                                               bars[index - 1]["close"], contracts[index - 1]["close"], rule)
                )
                if basis_rule is not None:
                    prior = bisect_left(times[pair], at*1000)
                    recent = bisect_left(times[pair], (at-7*24*HOUR)*1000)
                    carry = (cumulative[pair][prior]-cumulative[pair][recent])*horizon/(7*24)
                    entry = prior-recent >= 14 and observed_basis+min(carry, 0.) >= roundtrip+basis_rule.excess_bps/10_000
                if entry:
                    hedge, outlay = open_hedge(spot_open, future_open, equity * allocations[pair], cash,
                                               index + horizon, spot_costs, future_costs)
                    open_positions[pair] = hedge
                    cash -= outlay

        for pair in tuple(open_positions):
            hedge = open_positions[pair]
            worst = futures[pair]["marks"][index]["high"]
            collateral = hedge.margin + hedge.funding + hedge.units * (hedge.future - worst)
            if collateral <= FUTURES_BUFFER * hedge.units * worst:
                # Conservative hourly stress fill using separate extremes for the two legs.
                proceeds, result = settle(hedge, spot[pair][index]["low"], worst, spot_costs, future_costs)
                cash += proceeds
                outcomes.append(result)
                del open_positions[pair]
                forced += 1
        equity = cash + sum(position_value(hedge, spot[pair][index]["close"], futures[pair]["marks"][index]["close"])
                            for pair, hedge in open_positions.items())
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak * 100)
        if index % BLOCK == 0 or index == count:
            marks.append(equity - previous)
            previous = equity
    assert not open_positions and isclose(cash - budget, sum(row[0] for row in outcomes), abs_tol=1e-6)
    totals = [sum(row[index] for row in outcomes) for index in range(7)]
    interval = bootstrap_days(marks)
    return {"trades": len(outcomes), "wins": sum(row[0] > 0 for row in outcomes), "funding_events": events,
            "forced_closes": forced, "drawdown_pct": drawdown, "mean_week_ci95_cents": interval,
            "weekly_net_cents": marks,
            **dict(zip(("net_cents", "basis_cents", "funding_cents", "fees_cents", "friction_cents",
                        "spot_net_cents", "short_net_cents"),
                       [round(value) for value in totals], strict=True))}
