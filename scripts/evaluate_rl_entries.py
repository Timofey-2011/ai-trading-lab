"""Compare RL entries with equally frequent entries from the same ensemble."""

from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.market import INTERVALS
from lab.market_day import DayStart, load_day, market_votes
from scripts.evaluate_day_exits import PAIRS
from scripts.evaluate_day_rl import replay
from scripts.evaluate_matched_entries import random_schedule


DAYS = tuple(date(2026, 10, day) for day in (2, 5, 8, 11, 14, 17, 20, 23))
TRIALS = 1000


def compare_entries(setup, candles, votes, fills, rng):
    factor = ExecutionCosts.from_setup(setup).return_factor()
    step = INTERVALS[setup["interval"]]
    warmup, horizon = setup["warmup"], setup["horizon"]
    groups, counts = defaultdict(list), Counter()
    values = {}
    for pair, bars in candles.items():
        for entry in range(1, setup["count"] - horizon):
            if votes[entry - 1][pair]["vote"] != "up":
                continue
            start = bars[warmup + entry]["open"]
            end = bars[warmup + entry + horizon]["open"]
            point = (entry, pair)
            net = 10_000 * (end * factor / start - 1)
            values[point] = net
            groups[pair, entry * step // 3600].append((point, net))

    actual = []
    for fill in fills:
        if fill["side"] != "buy":
            continue
        entry = (fill["at"] - setup["start"]) // step
        if entry + horizon >= setup["count"]:
            continue
        pair = fill["pair"]
        counts[pair, entry * step // 3600] += 1
        actual.append(values[entry, pair])

    controls = np.array([sum(random_schedule(groups, counts, rng).values()) for _ in range(TRIALS)])
    fixed = sum(count for key, count in counts.items() if count == len(groups[key]))
    return actual, controls, fixed


def main():
    rng = np.random.default_rng(42)
    observed, controls = [], np.zeros(TRIALS)
    fixed = days_above = 0
    with TestClient(create_app(Path(".local/research/market-cache.sqlite3"), serve_ui=False)) as client:
        for day in DAYS:
            config = DayStart(day=day, budget=250_000, pairs=PAIRS, spread_bps=4, slippage_bps=3, request_id=uuid4())
            setup, candles = load_day(client.app.state.market, config)
            if setup["pairs"] != PAIRS:
                raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
            warmup = setup["warmup"]
            votes = [
                {pair: market_votes(bars[:warmup + cursor + 1], setup["interval"]) for pair, bars in candles.items()}
                for cursor in range(setup["count"])
            ]
            state, portfolio = replay(setup, candles, votes, "rl")
            actual, baseline, fixed_today = compare_entries(setup, candles, votes, state["fills"], rng)
            observed.extend(actual)
            controls += baseline
            fixed += fixed_today
            days_above += int(sum(actual) > np.median(baseline))
            print(day, "closed", portfolio["trades"], "comparable", len(actual),
                  "edge_bps", (sum(actual) - np.median(baseline)) / len(actual) if actual else None, flush=True)

    if not observed:
        return
    print({"entries": len(observed), "entries_in_fully_matched_groups": fixed,
           "rl_mean_bps": float(np.mean(observed)), "rl_profitable_entries": sum(value > 0 for value in observed),
           "control_mean_bps": float(np.median(controls) / len(observed)),
           "control_mean_bps_range_90": (np.quantile(controls, [.05, .95]) / len(observed)).tolist(),
           "controls_at_least_as_good": int((controls >= sum(observed)).sum()),
           "trials": TRIALS, "days_above_median": days_above}, flush=True)


if __name__ == "__main__":
    main()
