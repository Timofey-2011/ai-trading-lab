"""Compare ensemble entries with times sampled within the same pair, day and hour."""

from collections import defaultdict

import numpy as np
from fastapi.testclient import TestClient

from lab.main import create_app
from lab.market_day import step_day
from scripts.evaluate_day_research import snapshot


DAYS = ("09-03", "09-07", "09-10", "09-14", "09-17", "09-21", "09-24", "09-28")
HORIZON = 12
RANDOM_REPEATS = 400
PORTFOLIO_REPEATS = 30


def build_groups(day):
    setup, candles, _, candidates = day
    signaled = {(cursor, pair) for cursor, pair, _, _ in candidates}
    groups = defaultdict(list)
    sample_sizes = defaultdict(int)
    fee = setup["fee_bps"] / 10_000
    for pair, bars in candles.items():
        for cursor in range(setup["count"] - HORIZON - 1):
            entry = setup["warmup"] + cursor + 1
            opened = bars[entry]["open"]
            closed = bars[entry + HORIZON]["open"]
            net_return = closed * (1 - fee) / (opened * (1 + fee)) - 1
            # Group by the clock hour of the intended execution, rather than signal.
            key = pair, (bars[entry]["time"] - setup["start"]) // 3600
            point = (cursor, pair)
            groups[key].append((point, net_return))
            if point in signaled:
                sample_sizes[key] += 1
    return groups, sample_sizes, signaled


def random_schedule(groups, sample_sizes, rng):
    sample = {}
    for group, count in sample_sizes.items():
        opportunities = groups[group]
        for index in rng.choice(len(opportunities), size=count, replace=False):
            point, net_return = opportunities[index]
            sample[point] = net_return
    return sample


def portfolio_state(day, schedule, *, portfolio_exit=None, fee_bps=None):
    setup, candles, history, _ = day
    state = {"cash": setup["budget"], "positions": {}, "orders": [], "fees": 0}
    settings = {**setup, "horizon": HORIZON, "fee_bps": setup["fee_bps"] if fee_bps is None else fee_bps}
    peak = state["cash"]
    drawdown = 0.0
    for cursor, votes in enumerate(history):
        standardized = {
            pair: {**vote, "vote": "up" if (cursor, pair) in schedule else "skip",
                   "up": 3, "down": 0, "strength": 0}
            for pair, vote in votes.items()
        }
        inputs = {"setup": settings, "candles": candles, "cursor": cursor, "state": state}
        state, _ = step_day(inputs, observed_votes=standardized, portfolio_exit=portfolio_exit)
        peak = max(peak, state["equity"])
        drawdown = max(drawdown, (peak - state["equity"]) / peak)
    assert not state["positions"] and not state["orders"]
    return state, drawdown


def portfolio(day, schedule):
    setup = day[0]
    state, _ = portfolio_state(day, schedule)
    closed = [fill for fill in state["fills"] if fill["side"] == "sell"]
    return np.asarray([state["equity"] - setup["budget"], len(closed),
                       sum(fill["result"] > 0 for fill in closed), state["fees"]])


def main():
    rng = np.random.default_rng(42)
    simulated = np.zeros((RANDOM_REPEATS, 2))
    portfolio_controls = np.zeros((PORTFOLIO_REPEATS, 4), dtype=int)
    strategy_returns = []
    strategy_portfolio = np.zeros(4, dtype=int)
    positive_days = 0
    with TestClient(create_app()) as client:
        for date in DAYS:
            day = snapshot(client.app.state.market, date, horizons=(HORIZON,))
            groups, counts, signals = build_groups(day)
            actual = [value for entries in groups.values() for point, value in entries if point in signals]
            strategy_returns.extend(actual)
            daily_control_returns = []
            daily_policy = portfolio(day, signals)
            strategy_portfolio += daily_policy
            for index in range(RANDOM_REPEATS):
                matched = random_schedule(groups, counts, rng)
                values = np.asarray(list(matched.values()))
                simulated[index] += (values.sum(), (values > 0).sum())
                daily_control_returns.append(values.mean())
                if index < PORTFOLIO_REPEATS:
                    portfolio_controls[index] += portfolio(day, matched)

            difference_bps = 10_000 * (np.mean(actual) - np.median(daily_control_returns))
            positive_days += int(difference_bps > 0)
            print("day", date, "samples", len(actual), "dense_group_candidates",
                  sum(count for key, count in counts.items() if count == len(groups[key])),
                  "advantage_bps", round(difference_bps, 2), "portfolio", daily_policy.tolist(), flush=True)

    returns = np.asarray(strategy_returns)
    candidate_count = len(returns)
    print("signals", candidate_count, "wins", int((returns > 0).sum()), "mean_bps", 10_000 * returns.mean(),
          "days_above_median", positive_days)
    medians = np.median(simulated, axis=0)
    print("matched_candidate_median", "wins", medians[1], "mean_bps", 10_000 * medians[0] / candidate_count,
          "at_least_as_good", int((simulated[:, 0] >= returns.sum()).sum()), "runs", RANDOM_REPEATS)
    print("strategy_portfolio", strategy_portfolio.tolist())
    print("matched_portfolio_median", np.median(portfolio_controls, axis=0).tolist(),
          "at_least_as_good", int((portfolio_controls[:, 0] >= strategy_portfolio[0]).sum()),
          "runs", PORTFOLIO_REPEATS)


if __name__ == "__main__":
    main()
