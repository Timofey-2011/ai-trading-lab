"""Compare entry scenarios, paired exits and Q-learning with causal Meta-Agent estimates."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lab.main import create_app
from lab.research_archive import ROOT
from lab.walk_forward import portfolio, score
from scripts.evaluate_day_rl import replay
from scripts.evaluate_matched_entries import random_schedule
from scripts.evaluate_net_return import COSTS, PAIRS, STRESS, TRAIN, VALIDATION, predict, reframe
from scripts.evaluate_rl_entry_exit import paired
from scripts.evaluate_walk_forward import load_snapshot, save_report


HORIZON = 6
EXITS = ((6, None), (3, None), (12, None), (12, "trail"))
TEST = (
    tuple(date(2026, 1, day) for day in (4, 8, 14, 18, 26, 30)),
    tuple(date(2026, 2, day) for day in (3, 7, 11, 15, 21, 25)),
)
TRIALS = 1000


def opportunities(day):
    setup = day.setup
    max_horizon = max(horizon for horizon, _ in EXITS)
    for column, (pair, bars) in enumerate(day.candles.items()):
        for cursor in range(setup["count"] - max_horizon - 1):
            if day.votes[cursor][pair]["vote"] != "up":
                continue
            i = setup["warmup"] + cursor
            close = bars[i]["close"]
            continuation = close > bars[i - 12]["close"] and close > bars[i - 3]["close"]
            rebound = close > bars[i - 1]["close"] and bars[i - 1]["close"] < bars[i - 4]["close"]
            yield cursor, pair, column, continuation, rebound


def entry_scenarios(day, estimates):
    selections = {name: set() for name in ("continuation", "rebound", "meta_positive", "ensemble")}
    for cursor, pair, column, continuation, rebound in opportunities(day):
        point = cursor, pair
        selections["ensemble"].add(point)
        if continuation:
            selections["continuation"].add(point)
        if rebound:
            selections["rebound"].add(point)
        if estimates[cursor, column] > 0:
            selections["meta_positive"].add(point)
    return selections


def matched(day, schedule, rng):
    groups, counts = defaultdict(list), Counter()
    values = []
    for cursor, pair, column, *_ in opportunities(day):
        i = day.setup["warmup"] + cursor
        close = day.candles[pair][i]["close"]
        earlier = day.candles[pair][i - 12]["close"]
        regime = int(close / earlier > 1.001) - int(close / earlier < .999)
        key = pair, (cursor + 1) // 12, regime
        point = cursor, pair
        value = float(day.entry_returns[cursor, column] * 10_000)
        groups[key].append((point, value))
        if point in schedule:
            values.append(value)
            counts[key] += 1
    controls = np.array([sum(random_schedule(groups, counts, rng).values()) for _ in range(TRIALS)])
    return values, controls


def replay_with_meta(day, estimates, policy, checkpoint=None):
    votes = [
        {pair: {**vote, "expected_net_bps": float(estimates[index, column])}
         for column, (pair, vote) in enumerate(row.items())}
        for index, row in enumerate(day.votes)
    ] if estimates is not None else day.votes
    return replay(day.setup, day.candles, votes, policy, checkpoint)


def portfolio_report(days, schedules, exit_, costs=COSTS):
    horizon, rule = exit_
    rows = []
    for day, entries in zip(days, schedules, strict=True):
        setup = {**day.setup, **asdict(costs), "horizon": horizon}
        state = portfolio(replace(day, setup=setup), entries, portfolio_exit=rule)
        rows.append(score(state, setup["budget"], len(entries)))
    return {"net_cents": sum(row["net_cents"] for row in rows), "trades": sum(row["trades"] for row in rows),
            "positive_days": sum(row["net_cents"] > 0 for row in rows),
            "drawdown_pct": max(row["drawdown_pct"] for row in rows)}


def fixed_entries(days, schedules):
    return [[fill for fill in portfolio(day, entries)["fills"] if fill["side"] == "buy"]
            for day, entries in zip(days, schedules, strict=True)]


def paired_results(days, entries, exit_):
    return [value for day, buys in zip(days, entries, strict=True)
            for value in paired((day.setup, day.candles, None), buys, exit_)]


def main():
    snapshots = {}
    with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client, threadpool_limits(limits=1):
        def load(dates):
            days = []
            for day in dates:
                data, _ = load_snapshot(client.app.state.market, day, PAIRS, COSTS)
                snapshots[day.isoformat()] = data.provenance["minutes_sha256"]
                days.append(reframe(data, HORIZON, COSTS))
                print("snapshot", day, flush=True)
            return days

        assert TRAIN[-1] < VALIDATION[0] and VALIDATION[-1] < TEST[0][0] and TEST[0][-1] < TEST[1][0]
        train = load(TRAIN)
        x, y = zip(*((day.features[cursor, column], day.entry_returns[cursor, column] * 10_000)
                     for day in train for cursor, _, column, *_ in opportunities(day)), strict=True)
        model = make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(x, y)
        del train
        validation = load(VALIDATION)
        estimates = [predict(model, "ridge", day) for day in validation]
        scenarios = [entry_scenarios(day, estimate) for day, estimate in zip(validation, estimates, strict=True)]
        validation_scores = {
            name: portfolio_report(validation, [row[name] for row in scenarios], EXITS[0]) for name in scenarios[0]
        }
        selected = max((name for name, result in validation_scores.items() if result["trades"] >= 30),
                       key=lambda name: validation_scores[name]["net_cents"])
        val_entries = fixed_entries(validation, [row[selected] for row in scenarios])
        selected_exit = max(EXITS, key=lambda rule: float(np.mean(paired_results(validation, val_entries, rule))))
        print("frozen", selected, selected_exit, validation_scores, flush=True)
        checkpoints = {False: None, True: None}
        for day, estimate in zip(validation, estimates, strict=True):
            for enriched, checkpoint in checkpoints.items():
                state, _ = replay_with_meta(day, estimate if enriched else None, "rl", checkpoint)
                checkpoints[enriched] = state["rl"]
        del validation
        report = {"training": [day.isoformat() for day in TRAIN], "validation": [day.isoformat() for day in VALIDATION],
                  "training_samples": len(y), "selected_entry": selected, "selected_exit": selected_exit,
                  "validation_scores": validation_scores, "snapshots": snapshots, "windows": []}
        for dates in TEST:
            days = load(dates)
            forecasts = [predict(model, "ridge", day) for day in days]
            scenarios = [entry_scenarios(day, estimate) for day, estimate in zip(days, forecasts, strict=True)]
            rng = np.random.default_rng(42)
            entries = {}
            for name in scenarios[0]:
                schedules = [row[name] for row in scenarios]
                matches = [matched(day, schedule, rng) for day, schedule in zip(days, schedules, strict=True)]
                sample = [value for values, _ in matches for value in values]
                control = sum(result for _, result in matches)
                entries[name] = portfolio_report(days, schedules, EXITS[0]) | {
                    "sample": len(sample), "mean_bps": float(np.mean(sample)) if sample else None,
                    "matched_median_bps": float(np.median(control) / len(sample)) if sample else None,
                }
            chosen = [row[selected] for row in scenarios]
            fixed = fixed_entries(days, chosen)
            exits = {}
            for rule in EXITS:
                outcomes = paired_results(days, fixed, rule)
                exits[str(rule)] = {"entries": len(outcomes), "mean_bps": float(np.mean(outcomes)) if outcomes else None}
            agents = {}
            for policy in ("rl", "rl_frozen"):
                for enriched, checkpoint in checkpoints.items():
                    rows = [replay_with_meta(day, estimate if enriched else None, policy,
                                             checkpoint if policy == "rl_frozen" else None)[1]
                            for day, estimate in zip(days, forecasts, strict=True)]
                    agents[f"{policy}_{'meta' if enriched else 'plain'}"] = {
                        key: sum(row[key] for row in rows) for key in ("net_cents", "trades")
                    }
            window = {"dates": [day.isoformat() for day in dates], "entry": entries, "paired_exits": exits,
                      "combined": portfolio_report(days, chosen, selected_exit),
                      "combined_higher_costs": portfolio_report(days, chosen, selected_exit, STRESS), "rl": agents}
            report["windows"].append(window)
            save_report(report, Path(".local/rl-meta.json"))
            print("holdout", window, flush=True)


if __name__ == "__main__":
    main()
