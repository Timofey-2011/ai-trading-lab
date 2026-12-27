from math import ceil
from time import time
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .coordinator_replay import coordinator_replay
from .market import INTERVALS, SYMBOL, Interval, Market

START_BALANCE = 1000.0
ENGINE_VERSION = 1
MAX_BARS = 1000
PORTFOLIO_NAMES = ("cash", "hold", "momentum", "reversion", "ensemble")


class ReplayError(Exception):
    pass


class HistoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset: Annotated[str, Field(min_length=5, max_length=28)]
    interval: Interval
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=0)]


class ReplayConfig(HistoryConfig):
    fee_bps: Annotated[int, Field(ge=0, le=500)] = 10
    delay_bars: Annotated[int, Field(ge=1, le=12)] = 1


class ReplayCursor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cursor: Annotated[int, Field(ge=0, le=MAX_BARS)]
    revision: Annotated[int, Field(ge=0, le=2**63 - 1)]


def load_history(market: Market, config: HistoryConfig):
    if not SYMBOL.fullmatch(config.asset) or config.asset.upper() != config.asset:
        raise ReplayError("Выберите спотовую пару с USDT.")
    if not config.start < config.end <= time():
        raise ReplayError("Интервал должен начинаться до конца периода и завершаться в прошлом.")
    interval_seconds = INTERVALS[config.interval]
    if ceil((config.end - config.start) / interval_seconds) > MAX_BARS:
        raise ReplayError("Период включает более 1000 свечей. Сократите период или увеличьте интервал свечи.")
    result = market.candles(config.asset, config.interval, MAX_BARS, config.start, config.end)
    bars = [bar for bar in result["candles"]
            if bar["closed"] and config.start <= bar["time"] and bar["close_time"] <= config.end]
    if len(bars) < 2:
        raise ReplayError("В выбранном периоде меньше двух закрытых свечей.")
    if any(bar["time"] % interval_seconds or bar["close_time"] != bar["time"] + interval_seconds for bar in bars):
        raise ReplayError("Источник вернул свечи с несогласованными границами интервала.")
    return {
        **config.model_dump(), "source": result["source"], "fetched_at": result["fetched_at"],
        "cached_history": result["stale"], "engine_version": ENGINE_VERSION, "count": len(bars),
    }, bars


def targets(observed):
    """The strategy sees completed bars only, ending at its decision time."""
    latest = observed[-1]["close"]
    momentum = float(len(observed) > 1 and latest > observed[-2]["close"])
    sample = observed[-5:]
    reversion = float(len(sample) == 5 and latest < sum(bar["close"] for bar in sample) / len(sample))
    return {"cash": 0.0, "hold": 1.0, "momentum": momentum, "reversion": reversion,
            "ensemble": (1.0 + momentum + reversion) / 3}


class Portfolio:
    def __init__(self):
        self.cash = START_BALANCE
        self.units = 0.0
        self.target = 0.0
        self.peak = START_BALANCE
        self.max_drawdown = 0.0
        self.history = []
        self.fills = []
        self.fees = 0.0

    def trade(self, target, price, fee_rate, opened_at, decision_at, raw_price):
        if target == self.target:
            return
        self.target = target
        holdings = self.units * price
        equity = self.cash + holdings
        difference = target * equity - holdings
        if abs(difference) < 1e-9:
            return
        if difference > 0:
            notional = min(self.cash / (1 + fee_rate), difference / (1 + target * fee_rate))
            fee = notional * fee_rate
            self.cash = max(0.0, self.cash - notional - fee)
            self.units += notional / price
            side = "buy"
        else:
            notional = min(holdings, -difference / (1 - target * fee_rate))
            fee = notional * fee_rate
            self.cash += notional - fee
            self.units = max(0.0, self.units - notional / price)
            side = "sell"
        self.fees += fee
        self.fills.append({"time": opened_at, "decision_at": decision_at, "side": side,
                           "price": raw_price, "notional": notional, "fee": fee})

    def mark(self, price, closed_at):
        value = self.cash + self.units * price
        self.peak = max(self.peak, value)
        self.max_drawdown = max(self.max_drawdown, 100 * (1 - value / self.peak))
        self.history.append({"time": closed_at, "value": value})

    def summary(self, name):
        equity = self.history[-1]["value"] if self.history else START_BALANCE
        return {
            "id": name, "cash": self.cash, "equity": equity, "return_percent": 100 * (equity / START_BALANCE - 1),
            "max_drawdown_percent": self.max_drawdown, "fees": self.fees, "trade_count": len(self.fills),
            "history": self.history, "fills": list(reversed(self.fills[-20:])),
        }


def simulate(config, bars, cursor):
    """Compute the saved engine version over the visible prefix only."""
    observed = bars[:cursor]
    portfolios = {name: Portfolio() for name in PORTFOLIO_NAMES}
    if not observed:
        return [portfolio.summary(name) for name, portfolio in portfolios.items()]
    # Each virtual unit starts at one ruble. Subsequent marks use the pair's relative USDT price.
    reference = observed[0]["open"]
    fee_rate = config["fee_bps"] / 10_000
    delay = config["delay_bars"]
    decisions = []
    for index, bar in enumerate(observed):
        if index >= delay:
            decision_at, desired = decisions[index - delay]
            for name, portfolio in portfolios.items():
                portfolio.trade(desired[name], bar["open"] / reference, fee_rate, bar["time"], decision_at, bar["open"])
        for portfolio in portfolios.values():
            portfolio.mark(bar["close"] / reference, bar["close_time"])
        decisions.append((bar["close_time"], targets(observed[:index + 1])))
    return [portfolio.summary(name) for name, portfolio in portfolios.items()]


def replay_view(row, coordinator_archive=None):
    meta, bars, cursor, revision = row
    if meta["engine_version"] != ENGINE_VERSION:
        raise ReplayError("Для этого эксперимента требуется другая версия симулятора.")
    candles = bars[:cursor]
    portfolios = simulate(meta, bars, cursor)
    coordinator, coverage = (coordinator_replay(coordinator_archive, bars[0]["time"], candles, START_BALANCE)
                             if coordinator_archive is not None else ([], {"status": "archive_missing"}))
    return {
        "experiment": {**meta, "cursor": cursor, "revision": revision}, "initial_balance": START_BALANCE,
        "candles": candles, "portfolios": portfolios+coordinator, "coordinator": coverage,
    }
