"""Select and stress-test a virtual exit rule using full portfolio replays."""

from collections import defaultdict

from fastapi.testclient import TestClient

from lab.day_entries import entry_signal
from lab.day_exit_rules import PORTFOLIO_EXIT_RULES, exit_reason
from lab.main import create_app
from scripts.evaluate_day_research import snapshot
from scripts.evaluate_early_exits import fixed_entries
from scripts.evaluate_matched_entries import HORIZON, portfolio_state


VALIDATION = ("03-03", "03-06", "03-09", "03-12", "03-16", "03-19", "03-23", "03-27")
TEST = ("04-02", "04-06", "04-09", "04-12", "04-15", "04-19", "04-23", "04-27")
RULES = (None, *PORTFOLIO_EXIT_RULES)


def schedule_for(day, entry):
    setup, candles, _, candidates = day
    if entry == "ensemble":
        return {(cursor, pair) for cursor, pair, _, _ in candidates}
    return {
        (cursor, pair)
        for pair, bars in candles.items()
        for cursor in range(setup["count"] - HORIZON - 1)
        if entry_signal(bars[:setup["warmup"] + cursor + 1], entry)
    }


def paired_return(bars, entry, fee_bps, rule):
    fee = fee_bps / 10_000
    cost = bars[entry]["open"] * (1 + fee)
    final = entry + HORIZON
    peak = float("-inf")
    if rule:
        for cursor in range(entry, final - 1):
            current = 10_000 * (bars[cursor]["close"] * (1 - fee) / cost - 1)
            peak = max(peak, current)
            if exit_reason(rule, current, peak, cursor - entry + 1):
                final = cursor + 1
                break
    return bars[final]["open"] * (1 - fee) / cost - 1


def evaluate(days, rules, *, fee_bps=10, entry="ensemble"):
    metrics = {}
    schedules = [schedule_for(day, entry) for day in days]
    for rule in rules:
        profit = loss = wins = count = fees = positive_days = 0
        max_drawdown = 0.0
        early = early_losses = 0
        daily = []
        for day, schedule in zip(days, schedules, strict=True):
            state, drawdown = portfolio_state(day, schedule, portfolio_exit=rule, fee_bps=fee_bps)
            closed = [item for item in state["fills"] if item["side"] == "sell"]
            gross_profit = sum(item["result"] for item in closed if item["result"] > 0)
            gross_loss = -sum(item["result"] for item in closed if item["result"] < 0)
            day_result = state["equity"] - day[0]["budget"]
            assert day_result == gross_profit - gross_loss
            profit += gross_profit
            loss += gross_loss
            count += len(closed)
            day_wins = sum(item["result"] > 0 for item in closed)
            wins += day_wins
            fees += state["fees"]
            positive_days += int(day_result > 0)
            max_drawdown = max(max_drawdown, drawdown)
            triggered = [item for item in closed if item["reason"] not in
                         ("Конец торгового дня", "Истёк горизонт позиции")]
            early += len(triggered)
            early_losses += sum(item["result"] <= 0 for item in triggered)
            daily.append((day[0]["day"], day_result, day_wins, len(closed)))
        metrics[rule] = {
            "wins": wins, "trades": count, "net_cents": profit - loss, "fees_cents": fees,
            "profit_factor": round(profit / loss, 3) if loss else None,
            "mean_win_cents": round(profit / wins, 2) if wins else None,
            "max_drawdown_pct": round(max_drawdown * 100, 3), "positive_days": positive_days,
            "early": early, "early_nonwin": early_losses, "daily": daily,
        }
    return metrics


def report(phase, metrics):
    for rule, row in metrics.items():
        print(phase, rule or "timer", row, flush=True)


def main():
    with TestClient(create_app()) as client:
        market = client.app.state.market
        development = [snapshot(market, date, horizons=(HORIZON,)) for date in VALIDATION]
        validation = evaluate(development, RULES)
        report("selection_5m", validation)
        winner = max(RULES, key=lambda rule: (validation[rule]["wins"], validation[rule]["net_cents"]))
        print("selected", winner or "timer", flush=True)
        test = [snapshot(market, date, horizons=(HORIZON,)) for date in TEST]
        report("holdout_5m", evaluate(test, RULES))
        chosen = (None, winner) if winner else (None,)
        report("higher_fee_5m", evaluate(test, chosen, fee_bps=15))
        for entry in ("entry_rebound", "entry_continuation", "entry_breakout"):
            report(f"{entry}_5m", evaluate(test, chosen, entry=entry))

        paired = defaultdict(list)
        for day in test:
            setup, candles, _, _ = day
            for entry, pair in fixed_entries(day):
                for rule in chosen:
                    paired[rule].append(paired_return(candles[pair], entry, setup["fee_bps"], rule))
        for rule, returns in paired.items():
            print("fixed_entries", rule or "timer", "wins", sum(value > 0 for value in returns),
                  "trades", len(returns), "mean_net_pct", 100 * sum(returns) / len(returns), flush=True)

        longer = [snapshot(market, date, horizons=(HORIZON,), interval="15m") for date in TEST]
        report("holdout_15m", evaluate(longer, chosen))
    print("cash_control", {"wins": 0, "net_cents": 0, "max_drawdown_pct": 0})


if __name__ == "__main__":
    main()
