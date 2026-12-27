"""Compare a frozen exit-only RL policy against a timer on identical ranked entries."""

import json
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean

from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from lab.agents import cents
from lab.main import create_app
from lab.order_flow import FLOW_BARS, MIN_SELL_SHARE, taker_sell_share
from lab.walk_forward import bootstrap_days
from scripts.evaluate_ranked_entry_rl import COSTS, FIT, PAIRS, STRESS, TEST, dates, fit_ranker, run, signals, snapshot
from scripts.evaluate_walk_forward import save_report


EXIT_TRAIN = dates(9, (3, 7, 11, 15, 20, 25)) + dates(10, (3, 7, 12, 16, 22, 27))
TEST_WINDOWS = (dates(11, (2, 7, 12, 17, 23, 29)), TEST)
MIN_SUPPORT = 8
EARLY_EXIT_MARGIN_BPS = 3


@dataclass(frozen=True)
class Decision:
    state: tuple[int, bool, bool, bool]
    mark_bps: float
    sale_net: int


@dataclass(frozen=True)
class Trade:
    cost: int
    decisions: tuple[Decision, ...]

    def bps(self, pnl):
        return 10_000 * pnl / self.cost


def trade_trace(day, buy, costs):
    pair = buy["pair"]
    bars = day.candles[pair]
    warmup = day.setup["warmup"]
    entry = warmup + (buy["at"] - day.setup["start"]) // 300
    stop = min(entry + day.setup["horizon"], len(bars) - 1)
    base = Decimal(str(bars[warmup]["open"]))
    entry_price = costs.price(Decimal(str(bars[entry]["open"])) / base, "buy")
    units = Decimal(buy["amount"]) / entry_price
    cost = buy["amount"] + buy["fee"]

    def net(price):
        amount = cents(units * costs.price(Decimal(str(price)) / base, "sell"))
        return amount - cents(amount * costs.fee_rate) - cost

    decisions = []
    for index in range(entry, stop):
        marked = net(bars[index]["close"])
        recent = bars[index + 1 - FLOW_BARS:index + 1]
        share = taker_sell_share((row["quote_volume"], row["taker_buy_quote_volume"]) for row in recent)
        state = (stop - index, marked > 0, bars[index]["close"] > bars[index - 1]["close"],
                 share is not None and share >= MIN_SELL_SHARE)
        decisions.append(Decision(state, 10_000 * marked / cost, net(bars[index + 1]["open"])))
    return Trade(cost, tuple(decisions))


def fixed_entries(day, ranker, threshold, costs):
    day.setup["entry_allocation_pct"] = 20
    _, ranked = signals(day, ranker, threshold)
    portfolio, summary = run(day, ranked, "ensemble", costs=costs)
    trades = [trade_trace(day, fill, costs) for fill in portfolio["fills"] if fill["side"] == "buy"]
    sales = [fill["result"] for fill in portfolio["fills"] if fill["side"] == "sell"]
    assert sorted(trade.decisions[-1].sale_net for trade in trades) == sorted(sales)
    assert summary["net_cents"] == sum(sales)
    return trades


def exits_early(values):
    sell, wait = values
    return sell - wait >= EARLY_EXIT_MARGIN_BPS


def fit_exit_policy(trades):
    """Fit stop and continue action values backwards on complete training paths."""
    by_remaining = defaultdict(list)
    for trade in trades:
        for index, decision in enumerate(trade.decisions):
            by_remaining[decision.state[0]].append((trade, index))
    values = {}
    for remaining in sorted(by_remaining):
        if remaining == 1:
            continue
        samples = defaultdict(list)
        for trade, index in by_remaining[remaining]:
            decision, later = trade.decisions[index:index + 2]
            close = trade.bps(decision.sale_net)
            future = values.get(later.state)
            if future is None:
                # Unsupported states continue along the timer on this training path.
                hold = trade.bps(trade.decisions[-1].sale_net)
            else:
                hold = later.mark_bps + future[0 if exits_early(future) else 1]
            samples[decision.state].append((close - decision.mark_bps, hold - decision.mark_bps))
        for state, rows in samples.items():
            if len(rows) >= MIN_SUPPORT:
                values[state] = tuple(mean(column) for column in zip(*rows, strict=True))
    return values


def choose_exit(trade, policy):
    for index, decision in enumerate(trade.decisions[:-1]):
        values = policy.get(decision.state)
        if values is not None and exits_early(values):
            return index, decision.sale_net
    return len(trade.decisions) - 1, trade.decisions[-1].sale_net


def compare(trades_by_day, policy):
    rows = []
    for day, trades in trades_by_day:
        timer = [trade.decisions[-1].sale_net for trade in trades]
        exits = [choose_exit(trade, policy) for trade in trades]
        actual = [pnl for _, pnl in exits]
        rows.append({"day": day, "trades": len(trades), "timer_net": sum(timer), "rl_net": sum(actual),
                     "timer_wins": sum(pnl > 0 for pnl in timer), "rl_wins": sum(pnl > 0 for pnl in actual),
                     "early_exits": sum(index < len(trade.decisions) - 1
                                        for (index, _), trade in zip(exits, trades, strict=True)),
                     "improved": sum(right > left for right, left in zip(actual, timer, strict=True)),
                     "worsened": sum(right < left for right, left in zip(actual, timer, strict=True))})
    totals = {key: sum(row[key] for row in rows) for key in rows[0] if key != "day"}
    return {"days": rows, "totals": totals, "mean_daily_delta_ci95_cents":
            bootstrap_days([row["rl_net"] - row["timer_net"] for row in rows])}


def main():
    assert FIT[-1] < EXIT_TRAIN[0] and EXIT_TRAIN[-1] < TEST_WINDOWS[0][0] < TEST_WINDOWS[1][0]
    report = {"fit_dates": [str(day) for day in FIT], "rl_train_dates": [str(day) for day in EXIT_TRAIN],
              "pairs": PAIRS, "costs": vars(COSTS), "stress_costs": vars(STRESS), "snapshots": {}, "windows": [],
              "min_support": MIN_SUPPORT, "early_exit_margin_bps": EARLY_EXIT_MARGIN_BPS}
    with TestClient(create_app(Path(".local/research/market-cache.sqlite3"), serve_ui=False)) as client, threadpool_limits(limits=1):
        def load(period):
            for date in period:
                day = snapshot(client.app.state.market, date, include_all_entries=True)
                report["snapshots"][str(date)] = day.digest
                print("snapshot", date, flush=True)
                yield day

        ranker, threshold, samples, _ = fit_ranker(load(FIT))
        training = [trade for day in load(EXIT_TRAIN) for trade in fixed_entries(day, ranker, threshold, COSTS)]
        policy = fit_exit_policy(training)
        report.update(rank_fit_samples=samples, rank_threshold_bps=threshold, exit_training_trades=len(training),
                      exit_training_states=len(policy))
        print("exit_training", len(training), len(policy), flush=True)
        for period in TEST_WINDOWS:
            days = list(load(period))
            window = {}
            for label, costs in (("standard", COSTS), ("stress", STRESS)):
                trades_by_day = [(day.setup["day"], fixed_entries(day, ranker, threshold, costs)) for day in days]
                window[label] = compare(trades_by_day, policy)
            report["windows"].append(window)
            print(json.dumps(window), flush=True)
        save_report(report, Path(".local/ranked-exit-rl.json"))


if __name__ == "__main__":
    main()
