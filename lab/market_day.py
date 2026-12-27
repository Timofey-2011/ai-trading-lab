from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as midnight, timedelta, timezone
from decimal import Decimal
from time import time
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import day_rl
from .agents import assess, cents
from .day_entries import ENTRY_HORIZON, ENTRY_LABELS, EntryPolicy, entry_signal
from .day_exit import WAIT_BARS, choose_exit, exit_features, exit_stats, review_exits
from .day_exit_rules import PORTFOLIO_MODES, PortfolioExitRule, PortfolioExperiment, exit_reason
from .day_patterns import PATTERN_POLICIES, exit_pattern_features, group_vote, pattern_ballots, review_pattern_votes
from .execution import ExecutionCosts
from .market import INTERVALS, SYMBOL, MarketUnavailable, UnknownMarketAsset
from .market_features import market_indicators
from .order_flow import FLOW_BARS, MIN_SELL_SHARE, taker_sell_share
from .replay import ReplayError

Moscow = timezone(timedelta(hours=3))
WARMUP = 48
FEE_BPS = 10
HORIZON = 6
MAX_POSITIONS = 3


class DayStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    day: date
    budget: Annotated[int, Field(strict=True, ge=100, le=100_000_000_00)]
    interval: Literal["5m", "15m"] = "5m"
    pairs: Annotated[list[str], Field(min_length=2, max_length=8)]
    exit_policy: Literal["ensemble", "ensemble_strict", "timer", "adaptive", "cautious", "frozen",
                         "patterns_equal", "patterns_weighted"] | EntryPolicy | PortfolioExperiment | day_rl.RLPolicy | None = None
    rl_source_id: Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)] | None = None
    spread_bps: Annotated[int, Field(strict=True, ge=0, le=100)] | None = None
    slippage_bps: Annotated[int, Field(strict=True, ge=0, le=100)] | None = None
    request_id: UUID

    @model_validator(mode="after")
    def validate_rl_source(self):
        if self.exit_policy in day_rl.FLOW_POLICIES and self.interval != "5m":
            raise ValueError("Режим с потоком сделок использует пятиминутные свечи.")
        if self.exit_policy in day_rl.FROZEN_POLICIES and self.rl_source_id is None:
            raise ValueError("Для проверки выберите завершённый день обучения RL.")
        if self.rl_source_id is not None and self.exit_policy not in day_rl.RL_POLICIES:
            raise ValueError("День обучения RL доступен только для стратегий RL.")
        return self


class DayStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cursor: Annotated[int, Field(strict=True, ge=0, le=288)]
    pair: Annotated[str, Field(min_length=5, max_length=28)]


class DayRepeat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID


def load_day(market, config):
    if len(set(config.pairs)) != len(config.pairs) or any(
        not SYMBOL.fullmatch(pair) or pair.upper() != pair for pair in config.pairs
    ):
        raise ReplayError("Укажите от двух до восьми разных спотовых пар с USDT.")
    if config.day < date(2017, 7, 15) or config.day >= datetime.now(Moscow).date():
        raise ReplayError("Выберите завершившийся день по московскому времени в пределах истории Binance.")
    start = int(datetime.combine(config.day, midnight(), Moscow).timestamp())
    end = start + 86400
    if end > time():
        raise ReplayError("День ещё не завершился.")
    step = INTERVALS[config.interval]
    first = start - step * WARMUP
    expected = list(range(first, end, step))
    with_flow = config.exit_policy in day_rl.FLOW_POLICIES

    def fetch(pair):
        try:
            data = market.candles(pair, config.interval, len(expected), first, end,
                                  **({"include_flow": True} if with_flow else {}))
        except UnknownMarketAsset:
            return pair, None, "Пара отсутствует у источника."
        except MarketUnavailable:
            return pair, None, "История временно недоступна."
        bars = [bar for bar in data["candles"] if bar["closed"] and first <= bar["time"] < end]
        if [bar["time"] for bar in bars] != expected or any(bar["close_time"] != bar["time"] + step for bar in bars):
            return pair, None, "В периоде или прогреве есть пропуски."
        return pair, bars, data["stale"]

    with ThreadPoolExecutor(max_workers=4) as threads:
        rows = list(threads.map(fetch, config.pairs))
    data = {pair: bars for pair, bars, _ in rows if bars}
    excluded = {pair: note for pair, bars, note in rows if not bars}
    if len(data) < 2:
        details = " ".join(f"{pair}: {note}" for pair, note in excluded.items())
        raise ReplayError(f"Для сравнения нужны две пары с полной историей. {details}")
    return {
        "request": config.model_dump(mode="json", exclude={"request_id"}, exclude_none=True),
        "day": config.day.isoformat(),
        "budget": config.budget, "interval": config.interval, "start": start, "end": end, "count": 86400 // step,
        "pairs": list(data), "excluded": excluded,
        "cached": [pair for pair, bars, note in rows if bars and note],
        "warmup": WARMUP, "fee_bps": FEE_BPS,
        "horizon": ENTRY_HORIZON if with_flow or config.exit_policy in ENTRY_LABELS or config.exit_policy in PORTFOLIO_MODES
        else HORIZON, "source": "binance-spot",
        **({"exit_policy": config.exit_policy} if config.exit_policy else {}),
        **({"rl_source_id": config.rl_source_id} if config.rl_source_id else {}),
        **({"spread_bps": config.spread_bps} if config.spread_bps is not None else {}),
        **({"slippage_bps": config.slippage_bps} if config.slippage_bps is not None else {}),
    }, data


def market_votes(bars, interval, pattern_results=None):
    initial = assess(bars, interval, include_patterns=pattern_results is not None)
    rsi, adx, _, macd, _, _, vwap, flow = market_indicators(bars)[-1]
    specialists = [dict(name=item["name"], vote=item["vote"], note=item["note"]) for item in initial["agents"][:2]]
    evidence = {}
    if pattern_results is not None:
        ballots = pattern_ballots(initial["patterns"], pattern_results)
        for specialist, category in zip(specialists, ("chart", "candle"), strict=True):
            specialist["vote"] = group_vote(ballots, category)
        evidence["patterns"] = ballots
    for label, direction, reason in (
        ("Тренд", bool(macd > 0) if adx >= .20 and macd != 0 else None, "ADX и гистограмма MACD"),
        ("Импульс", True if rsi >= .55 else False if rsi <= .45 else None, "RSI(14)"),
        ("Объём", True if vwap > 0 and flow > .10 else False if vwap < 0 and flow < -.10 else None,
         "Положение относительно VWAP и направленный объём OBV"),
    ):
        specialists.append({"name": label, "vote": "skip" if direction is None else "up" if direction else "down", "note": reason})
    up = sum(item["vote"] == "up" for item in specialists)
    down = sum(item["vote"] == "down" for item in specialists)
    return {**evidence, "up": up, "down": down, "strength": float(adx), "specialists": specialists,
            "vote": "up" if up >= 2 and up - down >= 2 else "down" if down >= 2 and down - up >= 2 else "skip"}


def apply_vote_margin(vote, minimum):
    if vote["vote"] != "skip" and abs(vote["up"] - vote["down"]) < minimum:
        return {**vote, "vote": "skip", "withheld": vote["vote"]}
    return vote


def step_day(day, *, observed_votes=None, portfolio_exit: PortfolioExitRule | None = None):
    setup, data, state = (day[name] for name in ("setup", "candles", "state"))
    index = day["cursor"]
    if index >= setup["count"]:
        raise ReplayError("Торговый день завершён.")
    offset = setup["warmup"] + index
    first = setup["warmup"]
    policy = setup.get("exit_policy")
    entry_only = policy in ENTRY_LABELS
    exit_experiment = policy in PORTFOLIO_MODES
    uses_rl = policy in day_rl.RL_POLICIES
    uses_flow = policy in day_rl.FLOW_POLICIES
    uses_exit_learning = policy is not None and not (entry_only or exit_experiment or uses_rl)
    if exit_experiment:
        portfolio_exit = PORTFOLIO_MODES[policy]
    horizon = ENTRY_HORIZON if entry_only or exit_experiment else setup["horizon"]
    current = {pair: bars[offset] for pair, bars in data.items()}
    positions = dict(state["positions"])
    cash, fees = state["cash"], state["fees"]
    costs = ExecutionCosts.from_setup(setup)
    fee_rate = costs.fee_rate
    friction = state.get("friction", 0)
    fills = []

    def indexed_price(pair, field, cursor=offset):
        return Decimal(str(data[pair][cursor][field])) / Decimal(str(data[pair][first]["open"]))

    for order in state["orders"]:
        pair = order["pair"]
        reference = indexed_price(pair, "open")
        price = costs.price(reference, order["side"])
        if order["side"] == "sell":
            position = positions.pop(pair)
            notional = cents(Decimal(position["units"]) * price)
            fee = cents(notional * fee_rate)
            cash += notional - fee
            result = notional - fee - position["cost"]
        else:
            notional = int(Decimal(min(order["limit"], cash)) / (1 + fee_rate))
            if notional < 1:
                continue
            fee = cents(notional * fee_rate)
            cash -= notional + fee
            positions[pair] = {"units": str(Decimal(notional) / price), "cost": notional + fee,
                               "expires": index + horizon - 1}
            result = None
        fees += fee
        fill = {**order, "at": current[pair]["time"], "price": current[pair]["open"],
                "amount": notional, "fee": fee, "result": result}
        if costs.edge:
            units = Decimal(position["units"] if order["side"] == "sell" else positions[pair]["units"])
            reference_amount = cents(units * reference)
            extra = abs(notional - reference_amount)
            friction += extra
            fill.update(reference_price=fill["price"], friction=extra,
                        price=float(costs.price(Decimal(str(fill["price"])), order["side"])))
        fills.append(fill)

    at = next(iter(current.values()))["close_time"]
    uses_patterns = policy in PATTERN_POLICIES
    learned_policy = policy in ("adaptive", "cautious") or uses_patterns
    if entry_only:
        votes = {}
        for pair, bars in data.items():
            allowed = index + 1 + horizon < setup["count"] and entry_signal(bars[:offset + 1], policy)
            direction = "up" if allowed else "skip"
            note = "Вход на следующем открытии" if allowed else "Условия для входа отсутствуют"
            votes[pair] = {"up": 3 if allowed else 0, "down": 0, "strength": 0, "vote": direction,
                           "specialists": [{"name": ENTRY_LABELS[policy], "vote": direction, "note": note}]}
    elif observed_votes is not None and not uses_patterns:
        votes = observed_votes
    elif uses_patterns:
        def opening(pair, cursor):
            return data[pair][first + cursor]["open"]

        pattern_learning = review_pattern_votes(state.get("pattern_learning", {}), index, opening)
        results = pattern_learning["results"] if policy == "patterns_weighted" else {}
        votes = {pair: market_votes(bars[:offset + 1], setup["interval"], results) for pair, bars in data.items()}
        if index + 1 + WAIT_BARS < setup["count"]:
            for pair, vote in votes.items():
                pattern_learning["pending"].extend(
                    {"pair": pair, "kind": hit["kind"], "direction": hit["direction"], "due": index + 1 + WAIT_BARS}
                    for hit in vote["patterns"] if hit["age"] == 0
                )
    else:
        votes = {pair: market_votes(bars[:offset + 1], setup["interval"]) for pair, bars in data.items()}
    if policy == "ensemble_strict":
        votes = {pair: apply_vote_margin(vote, 3) for pair, vote in votes.items()}
    measure_signals = policy in ("ensemble", "ensemble_strict")
    positions = {pair: {**position, "value": cents(Decimal(position["units"]) * indexed_price(pair, "close"))}
                 for pair, position in positions.items()}
    equity = cash + sum(position["value"] for position in positions.values())
    allow_entries = allow_signal_exits = True
    rl_votes = votes
    if uses_flow:
        rl_votes = {}
        for pair, vote in votes.items():
            recent = data[pair][offset + 1 - FLOW_BARS:offset + 1]
            sell_share = taker_sell_share((bar["quote_volume"], bar["taker_buy_quote_volume"]) for bar in recent)
            confirmed = sell_share is not None and sell_share >= MIN_SELL_SHARE
            rl_votes[pair] = {**vote, "taker_sell_share": sell_share,
                              "vote": "skip" if vote["vote"] == "down" and not confirmed else vote["vote"]}
    if uses_rl:
        observation = (None, ()) if index == setup["count"] - 1 else day_rl.observe(
            rl_votes, positions, equity, cash, index, setup["count"], MAX_POSITIONS
        )
        rl_state, rl_event = day_rl.decide(
            state["rl"] if "rl" in state else day_rl.new_checkpoint(),
            observation=observation, equity=equity, budget=setup["budget"], train=policy in day_rl.TRAINING_POLICIES,
            day=setup["day"], index=index,
        )
        allow_entries, allow_signal_exits = day_rl.ACTIONS.get(rl_event["action"], (False, False))
    if uses_exit_learning:
        def net_proceeds(example, cursor):
            pair = example["pair"]
            price = costs.price(indexed_price(pair, "open", first + cursor), "sell")
            notional = cents(Decimal(example["units"]) * price)
            return notional - cents(notional * fee_rate)

        exit_learning, reviews = review_exits(state.get("exit_learning", {}), index, net_proceeds,
                                              train=learned_policy)
    orders = []
    for pair, position in positions.items():
        last_exit = index == setup["count"] - 2
        down = allow_signal_exits and rl_votes[pair]["vote"] == "down" and policy != "timer" and not exit_experiment
        expired = index >= position["expires"]
        sell = last_exit or down or expired
        reason = ("Конец торгового дня" if last_exit else
                  "Сигнал вниз подтверждён потоком продаж" if down and uses_flow else
                  "Согласованный сигнал вниз" if down else "Истёк горизонт позиции")
        if portfolio_exit is not None and not sell:
            marked = cents(Decimal(position["units"]) * costs.price(indexed_price(pair, "close"), "sell"))
            proceeds = marked - cents(marked * fee_rate)
            net_bps = 10_000 * (proceeds - position["cost"]) / position["cost"]
            peak_bps = max(position.get("peak_net_bps", net_bps), net_bps)
            position["peak_net_bps"] = peak_bps
            held = horizon - (position["expires"] - index)
            rule_reason = exit_reason(portfolio_exit, net_bps, peak_bps, held)
            if rule_reason:
                reason, sell = rule_reason, True
        if uses_exit_learning and index + 1 + WAIT_BARS < setup["count"]:
            baseline = sell
            model_policy = learned_policy or policy == "frozen"
            features = exit_features(data[pair][:offset + 1], votes[pair]) if model_policy else []
            if uses_patterns:
                features.extend(exit_pattern_features(votes[pair]["patterns"]))
            if model_policy:
                sell = choose_exit(features, exit_learning["weights"], baseline, cautious=policy != "adaptive")
            override = sell != baseline
            if override or policy == "adaptive":
                reason = "Решение обучаемого агента выхода"
            exit_learning["pending"].append(
                {"pair": pair, "decision_at": at, "due": index + 1 + WAIT_BARS, "units": position["units"],
                 "sell": sell, "features": features, "override": override}
            )
        if sell:
            order = {"side": "sell", "pair": pair, "decision_at": at, "reason": reason}
            if measure_signals and down and not expired and not last_exit:
                order["signal_margin"] = votes[pair]["down"] - votes[pair]["up"]
            if measure_signals and expired and not last_exit:
                order["reason"] = "Истёк горизонт позиции"
            orders.append(order)
    last_entry = setup["count"] - 1 - horizon if exit_experiment else setup["count"] - 2
    if allow_entries and index < last_entry:
        ranked = sorted((pair for pair in votes if pair not in positions and votes[pair]["vote"] == "up"),
                        key=lambda pair: (0, 0, 0, pair) if exit_experiment else
                        (votes[pair].get("entry_score_bps", 0), votes[pair]["up"] - votes[pair]["down"],
                         votes[pair]["strength"], pair),
                        reverse=True)
        available = cash
        for pair in ranked[:MAX_POSITIONS - len(positions) + len(orders)]:
            agreement = votes[pair]["up"] - votes[pair]["down"]
            portion = 20 if exit_experiment else 30 if agreement >= 4 else 20 if agreement >= 3 else 10
            portion = setup.get("entry_allocation_pct", portion)
            budget = min(available, equity * portion // 100)
            if budget < 2:
                continue
            available -= budget
            order = {"side": "buy", "pair": pair, "limit": budget, "decision_at": at,
                     "reason": f"Согласие {votes[pair]['up']}:{votes[pair]['down']} · лимит {portion}% капитала"}
            if entry_only:
                order["reason"] = f"{ENTRY_LABELS[policy]} · лимит {portion}% капитала"
            elif "entry_score_bps" in votes[pair]:
                order["reason"] = f"Оценка {votes[pair]['entry_score_bps']:+.1f} б.п. · лимит {portion}% капитала"
            if measure_signals:
                order["signal_margin"] = agreement
            orders.append(order)
    event = {"cursor": index + 1, "at": at, "votes": rl_votes, "fills": fills, "orders": orders, "equity": equity}
    next_state = {"cash": cash, "positions": positions, "orders": orders, "equity": equity, "fees": fees,
                  "fills": [*state.get("fills", ()), *fills]}
    if costs.edge:
        next_state["friction"] = friction
    if "peak_equity" in state:
        peak = max(state["peak_equity"], equity)
        next_state["peak_equity"] = peak
        next_state["max_drawdown_pct"] = max(state["max_drawdown_pct"], 100 * (peak - equity) / peak)
    if uses_exit_learning:
        next_state["exit_learning"] = exit_learning
        event["exit_reviews"] = reviews
    if uses_patterns:
        next_state["pattern_learning"] = pattern_learning
    if uses_rl:
        next_state["rl"] = rl_state
        event["rl"] = rl_event
    return next_state, event


def day_view(day, pair):
    setup = day["setup"]
    if pair not in day["candles"]:
        pair = setup["pairs"][0]
    first = setup["warmup"]
    state = {key: value for key, value in day["state"].items() if key not in ("exit_learning", "pattern_learning", "rl")}
    if day["setup"].get("exit_policy") in PATTERN_POLICIES:
        state["pattern_stats"] = day["state"].get("pattern_learning", {}).get("results", {})
    policy = day["setup"].get("exit_policy")
    if policy in day_rl.RL_POLICIES:
        checkpoint = day["state"]["rl"]
        state["rl_stats"] = {
            "version": checkpoint["version"], "states": len(checkpoint["q"]),
            "updates": checkpoint["updates"], "day_updates": checkpoint["day_updates"],
        }
    elif policy and policy not in ENTRY_LABELS and policy not in PORTFOLIO_MODES:
        state["exit_stats"] = exit_stats() | day["state"].get("exit_learning", {}).get("stats", {})
    return {key: day[key] for key in ("id", "cursor", "setup", "events")} | {
        "state": state,
        "pair": pair, "bars": day["candles"][pair][first:first + day["cursor"]],
    }
