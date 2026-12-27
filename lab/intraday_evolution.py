"""Causal specialist votes and fully collateralized, monthly virtual portfolios."""

from dataclasses import dataclass

import numpy as np

from .carry_research import FUTURES_BUFFER
from .execution import ExecutionCosts
from .trend_research import HOUR


@dataclass(frozen=True)
class Policy:
    review: int
    fast: int
    slow: int
    trend_weight: int
    fast_weight: int
    pullback_weight: int
    volume_weight: int
    threshold: float
    breadth: bool


@dataclass(frozen=True)
class SpotExecution:
    times: np.ndarray
    opens: np.ndarray
    marks: np.ndarray
    costs: ExecutionCosts | None = None
    entry_allowed: np.ndarray | None = None


def lag(values, n):
    return np.concatenate((np.repeat(values[:1], n, axis=0), values[:-n]), axis=0)


def rolling_mean(values, n):
    cumulative = np.cumsum(values, axis=0)
    return (cumulative - np.vstack((np.zeros_like(values[:n]), cumulative[:-n]))) / n


class HourlyMarket:
    def __init__(self, contracts):
        pairs = list(contracts)
        self.times = np.array([b["time"] for b in contracts[pairs[0]]["trades"]])
        if len(self.times) < 169 or not np.all(np.diff(self.times) == HOUR):
            raise ValueError("Incomplete hourly history")

        def column(group, name):
            return np.array([[b[name] for b in contracts[p][group]] for p in pairs], dtype=float).T

        self.opens = column("trades", "open")
        closes = column("trades", "close")
        self.marks = column("marks", "close")
        self.high_marks = column("marks", "high")
        self.funding = np.zeros_like(closes)
        self.funding_at_close = np.zeros_like(closes)
        self.adverse_receipts = np.zeros_like(closes)
        for j, p in enumerate(pairs):
            c = contracts[p]
            if any(not np.array_equal(self.times, [b["time"] for b in c[k]]) for k in ("marks", "trades")):
                raise ValueError(f"{p}: unsynchronized hourly archive")
            times = np.array([r["time_ms"] for r in c["funding"]])
            amounts = np.array([r["rate"] * r["mark"] for r in c["funding"]])
            cumulative = np.r_[0, np.cumsum(amounts)]
            at_open = np.searchsorted(times, self.times * 1000, side="right")
            before_end = np.searchsorted(times, (self.times + HOUR) * 1000, side="left")
            self.funding[:, j] = cumulative[at_open]
            self.funding_at_close[:, j] = cumulative[before_end]
            # Lower bound on short funding within the hour, independent of order of payments.
            adverse = np.r_[0, np.cumsum(np.minimum(amounts, 0))]
            self.adverse_receipts[:, j] = adverse[before_end] - adverse[at_open]
        log_close = np.log(closes)
        noise = rolling_mean(np.abs(log_close - lag(log_close, 1)), 48)
        self.daily_vol = np.sqrt(24 * rolling_mean((log_close - lag(log_close, 1))**2, 168))
        self.trends = {n: np.tanh((log_close - lag(log_close, n)) /
                                  np.maximum(noise * np.sqrt(n), 1e-10)) for n in (6, 12, 24, 48, 96, 168)}
        ranges = column("trades", "high") - column("trades", "low")
        volume = column("trades", "volume")
        relative_volume = np.minimum(volume / np.maximum(rolling_mean(volume, 24), 1e-10), 3)
        self.pressure = np.tanh(rolling_mean((closes-self.opens) / np.maximum(ranges, 1e-10) * relative_volume, 3))

    def signals(self, rule):
        fast, slow = self.trends[rule.fast], self.trends[rule.slow]
        pullback = np.where(fast * slow < 0, -fast * np.abs(slow), 0)
        weights = (rule.trend_weight, rule.fast_weight, rule.pullback_weight, rule.volume_weight)
        score = (weights[0]*slow + weights[1]*fast + weights[2]*pullback + weights[3]*self.pressure) / max(1, sum(weights))
        target = np.where(np.abs(score) >= rule.threshold, np.sign(score), 0)
        if rule.breadth:
            consensus = np.sign(np.sign(slow).sum(axis=1, keepdims=True))
            target = np.where(target == consensus, target, 0)
        return target.astype(np.int8)


def confirmed_targets(proposals):
    """Stay in the previous state until two consecutive scheduled reviews agree."""
    updates = np.zeros_like(proposals, dtype=bool)
    updates[1:] = proposals[1:] == proposals[:-1]
    latest = np.maximum.accumulate(np.where(updates, np.arange(len(proposals))[:, None], -1), axis=0)
    return np.where(latest >= 0, np.take_along_axis(proposals, latest, axis=0), 0)


def replay_month(market, signals, first, last, review, costs, budget, *, details=False, confirm=False,
                 forced_close=False, vol_target=None, weights=None, include_equity=False, margin_share=.60,
                 trade_details=False, fill_details=False, spot_longs=None):
    """First and last are executable opens. Each sleeve reinvests independently after a round trip."""
    if first < 169 or last <= first or last >= len(market.times) or review <= 0:
        raise ValueError("Invalid month or warm-up")
    if not 0 < margin_share <= 1:
        raise ValueError("Margin share must be positive and covered by the virtual budget")
    if spot_longs is not None:
        if (spot_longs.opens.shape != market.opens.shape or spot_longs.marks.shape != market.marks.shape
                or not np.array_equal(spot_longs.times[first:last+1], market.times[first:last+1])):
            raise ValueError("Spot execution must align with the futures candle times and pairs")
        if any(not np.all(np.isfinite(prices[first:last+1]) & (prices[first:last+1] > 0))
               for prices in (spot_longs.opens, spot_longs.marks)):
            raise ValueError("Spot execution requires complete positive prices")
        if spot_longs.entry_allowed is not None and spot_longs.entry_allowed.shape != market.opens.shape:
            raise ValueError("Spot routing decisions must align with the futures candle times and pairs")
    ticks = np.arange(first, last)
    # Target at the first open of each review uses the previous completed hour.
    proposals = signals[first-1:last-1:review]
    if confirm:
        proposals = confirmed_targets(proposals)
    direction = proposals[(ticks-first)//review]
    fee, edge = float(costs.fee_rate), float(costs.edge)
    if weights is None:
        sleeves = np.full(direction.shape[1], budget / direction.shape[1])
    else:
        weights = np.asarray(weights)
        if (weights.shape != (direction.shape[1],) or not np.all(np.isfinite(weights))
                or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)):
            raise ValueError("Portfolio weights must be positive and sum to one")
        sleeves = budget * weights
    net = fees = friction = funding = 0.0
    trades = 0
    closures = []
    trade_log = []
    equity_path = np.zeros(last-first+1) if details or include_equity else None
    available_path = np.zeros(last-first+1) if include_equity else None
    for j in range(direction.shape[1]):
        sides = direction[:, j]
        starts = np.r_[0, np.flatnonzero(sides[1:] != sides[:-1])+1]
        stops = np.r_[starts[1:], len(sides)]
        side = sides[starts]
        left, right = first + starts, first + stops
        entry_ref, exit_ref = market.opens[left, j], market.opens[right, j]
        spot_segment = side > 0 if spot_longs is not None else np.zeros_like(side, dtype=bool)
        fill_fee, fill_edge = fee, edge
        if spot_longs is not None:
            if spot_longs.entry_allowed is not None:
                spot_segment &= spot_longs.entry_allowed[left-1, j]
            entry_ref[spot_segment] = spot_longs.opens[left[spot_segment], j]
            exit_ref[spot_segment] = spot_longs.opens[right[spot_segment], j]
            if spot_longs.costs is not None:
                fill_fee = np.where(spot_segment, float(spot_longs.costs.fee_rate), fee)
                fill_edge = np.where(spot_segment, float(spot_longs.costs.edge), edge)
        entry = entry_ref * (1 + side*fill_edge)
        # Fractional units per starting sleeve cent, including room for the entry fee.
        allocation = margin_share
        if vol_target is not None:
            allocation *= np.minimum(1, vol_target / np.maximum(market.daily_vol[left-1, j], 1e-10))
        units = np.where(side != 0, allocation / (entry * (1 + fill_fee)), 0)
        pos = np.repeat(left, stops-starts)
        short = sides < 0
        lower_bound = (2 * market.opens[pos, j] * (1-edge) + market.funding[ticks, j] - market.funding[pos, j]
                       + market.adverse_receipts[ticks, j] - (1+FUTURES_BUFFER)*market.high_marks[ticks, j])
        long_buffer = ((1-FUTURES_BUFFER) * market.marks[ticks, j]
                       - (market.funding_at_close[ticks, j] - market.funding[pos, j]))
        exit_buffer = 2*entry + market.funding[right, j] - market.funding[left, j] - (1+FUTURES_BUFFER)*exit_ref
        spot_ticks = np.repeat(spot_segment, stops-starts)
        futures_long = (sides > 0) & ~spot_ticks
        breaches = (short & (lower_bound <= 0)) | (futures_long & (long_buffer <= 0))
        gap_breaches = (side < 0) & (exit_buffer <= 0)
        if not forced_close and (np.any(breaches) or np.any(gap_breaches)):
            raise ValueError("Position requires forced-close modeling")
        exit_funding = market.funding[right, j].copy()
        forced_at = {}
        if forced_close:
            for tick in ticks[breaches]:
                segment = int(np.searchsorted(right, tick, side="right"))
                if segment in forced_at:
                    continue
                forced_at[segment] = int(tick)
                if side[segment] < 0:
                    exit_ref[segment] = market.high_marks[tick, j]
                    exit_funding[segment] = market.funding[tick, j] + market.adverse_receipts[tick, j]
                else:
                    exit_ref[segment] = market.marks[tick, j]
                    exit_funding[segment] = market.funding_at_close[tick, j]
            for segment in np.flatnonzero(gap_breaches):
                forced_at.setdefault(int(segment), int(right[segment]))
        exit_price = exit_ref * (1 - side*fill_edge)
        paid = units * (entry + exit_price) * fill_fee
        impact = units * (entry_ref + exit_ref) * fill_edge
        carry = -side * units * (exit_funding - market.funding[left, j])
        carry[spot_segment] = 0
        price_pnl = side * units * (exit_ref - entry_ref)
        pnl = price_pnl + carry - paid - impact
        if np.any(1+pnl <= 0):
            raise ValueError("Position exhausted the virtual sleeve")
        starting = sleeves[j] * np.r_[1, np.cumprod(1+pnl[:-1])]
        if trade_details or fill_details:
            for k in np.flatnonzero(side):
                trade_log.append({"pair_index": j, "direction": int(side[k]),
                                  "entry_utc": int(market.times[left[k]]),
                                  "exit_utc": int(market.times[forced_at.get(k, right[k])]),
                                  "price_pnl_cents": float(starting[k]*price_pnl[k]),
                                  "cost_cents": float(starting[k]*(paid[k]+impact[k])),
                                  "funding_cents": float(starting[k]*carry[k]),
                                  "net_cents": float(starting[k]*pnl[k])})
                if fill_details:
                    trade_log[-1].update(quantity=float(starting[k]*units[k]), entry_reference=float(entry_ref[k]),
                                         exit_reference=float(exit_ref[k]), forced_exit=k in forced_at)
                    if spot_longs is not None:
                        trade_log[-1]["venue"] = "spot" if spot_segment[k] else "futures"
        closures.extend({"pair_index": j, "entry_utc": int(market.times[left[k]]),
                         "trigger_hour_utc": int(market.times[tick]), "execution_reference": float(exit_ref[k]),
                         "entry_reference": float(entry_ref[k]), "net_cents": float(starting[k]*pnl[k])}
                        for k, tick in forced_at.items())
        net += starting @ pnl
        fees += starting @ paid
        friction += starting @ impact
        funding += starting @ carry
        trades += int(np.count_nonzero(side))
        if equity_path is not None:
            qty = np.repeat(units * starting, stops-starts)
            balance = np.repeat(starting, stops-starts)
            accrued = market.funding_at_close[ticks, j] - market.funding[pos, j]
            paid_entry = np.repeat(entry, stops-starts)
            marks = market.marks[ticks, j]
            mark_fee = fee
            if spot_longs is not None:
                marks[spot_ticks] = spot_longs.marks[ticks[spot_ticks], j]
                accrued[spot_ticks] = 0
                if spot_longs.costs is not None:
                    mark_fee = np.repeat(fill_fee, stops-starts)
            marked = balance + qty * (sides*(marks-paid_entry-accrued) - paid_entry*mark_fee)
            if available_path is not None:
                available = np.maximum(0, balance - qty * paid_entry * (1+mark_fee))
            for k, tick in forced_at.items():
                marked[tick-first:stops[k]] = starting[k] * (1+pnl[k])
                if available_path is not None:
                    available[tick-first:stops[k]] = starting[k] * (1+pnl[k])
            equity_path[:-1] += marked
            equity_path[-1] += starting[-1] * (1+pnl[-1])
            if available_path is not None:
                available_path[:-1] += available
                available_path[-1] += starting[-1] * (1+pnl[-1])
    out = {"net_cents": float(net), "return_pct": float(100*net/budget), "trades": trades}
    if forced_close:
        out["forced_closes"] = closures
    if trade_details or fill_details:
        out["trade_log"] = sorted(trade_log, key=lambda trade: (trade["entry_utc"], trade["pair_index"]))
    if equity_path is not None:
        path = np.r_[budget, equity_path]
        if not np.isclose(path[-1], budget+net):
            raise ValueError("Incomplete portfolio settlement")
        if include_equity:
            out["equity_cents"] = equity_path.tolist()
            out["available_cents"] = available_path.tolist()
    if details:
        out.update(fees_cents=float(fees), friction_cents=float(friction), funding_cents=float(funding),
                   drawdown_pct=float(100*np.max(1-path/np.maximum.accumulate(path))))
    return out
