"""Fit an ensemble filter and measure its contribution with and without RL."""

import json
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.market_day import DayStart, load_day, market_votes
from lab.order_flow import FLOW_BARS, MIN_SELL_SHARE, taker_sell_share
from lab.walk_forward import bootstrap_days
from scripts.evaluate_day_rl import replay
from scripts.evaluate_walk_forward import save_report


PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
COSTS = ExecutionCosts(10, 4, 3)
STRESS = ExecutionCosts(10, 8, 6)
MIN_VALIDATION_TRADES = 30
COVERAGES = (.25, .50, .75)
SIGNS = {"up": 1, "skip": 0, "down": -1}


@dataclass
class Snapshot:
    setup: dict
    candles: dict
    votes: list
    candidates: list
    features: list
    labels: list
    digest: str


def dates(month, days):
    return tuple(date(2026, month, day) for day in days)


FIT = dates(8, (2, 5, 8, 12, 16, 20, 24, 28))
TRAIN_RL = dates(9, (3, 7, 11, 15, 20, 25))
VALIDATE = dates(10, (3, 7, 12, 16, 22, 27))
TEST = (dates(11, (1, 3, 5, 8, 11)), dates(11, (16, 18, 21, 24, 28)))


def entry_label(bars, offset, horizon, costs):
    """Entry and time exit are filled on future opens, following a closed signal bar."""
    entry, exit_ = bars[offset + 1]["open"], bars[offset + 1 + horizon]["open"]
    return int(exit_ / entry * costs.return_factor() > 1)


def snapshot(market, day, *, include_all_entries=False):
    config = DayStart(day=day, budget=250_000, interval="5m", pairs=PAIRS, exit_policy="rl_flow",
                      spread_bps=COSTS.spread_bps, slippage_bps=COSTS.slippage_bps, request_id=uuid4())
    setup, candles = load_day(market, config)
    if setup["pairs"] != PAIRS:
        raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
    return snapshot_from_candles(setup, candles, include_all_entries=include_all_entries)


def snapshot_from_candles(setup, candles, *, include_all_entries=False, label_entries=True):
    digest = sha256(json.dumps(candles, sort_keys=True).encode()).hexdigest()
    setup = {key: value for key, value in setup.items() if key != "exit_policy"}
    votes, candidates, features, labels = [], [], [], []
    horizon = setup["horizon"]
    for cursor in range(setup["count"]):
        offset = setup["warmup"] + cursor
        step = {}
        for pair, bars in candles.items():
            vote = market_votes(bars[:offset + 1], setup["interval"])
            recent = bars[offset + 1 - FLOW_BARS:offset + 1]
            share = taker_sell_share((row["quote_volume"], row["taker_buy_quote_volume"]) for row in recent)
            if vote["vote"] == "down" and (share is None or share < MIN_SELL_SHARE):
                vote = {**vote, "vote": "skip"}
            can_hold = cursor + 1 + horizon < setup["count"]
            if vote["vote"] == "up" and not can_hold:
                vote = {**vote, "vote": "skip"}
            step[pair] = vote
            if can_hold and (include_all_entries or vote["vote"] == "up"):
                candidates.append((cursor, pair))
                features.append([*(SIGNS[item["vote"]] for item in vote["specialists"]),
                                 vote["strength"], 0 if share is None else share - .5])
                if label_entries:
                    labels.append(entry_label(bars, offset, horizon, COSTS))
        votes.append(step)
    return Snapshot(setup, candles, votes, candidates, features, labels, digest)


def probabilities(day, weights):
    return weights.predict_proba(day.features)[:, 1] if day.features else []


def select_entries(day, scores, threshold):
    entries = {item for item, score in zip(day.candidates, scores, strict=True) if score >= threshold}
    return [{pair: {**vote, "vote": "skip"} if vote["vote"] == "up" and (cursor, pair) not in entries else vote
             for pair, vote in row.items()} for cursor, row in enumerate(day.votes)]


def run(day, votes, policy, checkpoint=None, costs=COSTS):
    setup = {**day.setup, **vars(costs)}
    return replay(setup, day.candles, votes, policy, checkpoint)


def summarize(rows):
    counts = {key: sum(row[key] for row in rows) for key in ("net_cents", "trades", "wins")}
    return {**counts, "days": len(rows),
            "precision": counts["wins"] / counts["trades"] if counts["trades"] else None,
            "positive_days": sum(row["net_cents"] > 0 for row in rows),
            "mean_daily_net_ci95_cents": bootstrap_days([row["net_cents"] for row in rows])}


def evaluate(days, weights, threshold, checkpoint, plain_checkpoint, costs=COSTS):
    rows = {name: [] for name in ("ensemble", "rl", "filtered_ensemble", "filtered_rl", "cash")}
    for day in days:
        filtered = select_entries(day, probabilities(day, weights), threshold)
        for name, votes, policy, source in (
            ("ensemble", day.votes, "ensemble", None), ("rl", day.votes, "rl_flow_frozen", plain_checkpoint),
            ("filtered_ensemble", filtered, "ensemble", None), ("filtered_rl", filtered, "rl_flow_frozen", checkpoint),
            ("cash", day.votes, "cash", None),
        ):
            _, outcome = run(day, votes, policy, source, costs)
            rows[name].append(outcome)
    return {name: summarize(outcomes) for name, outcomes in rows.items()}


def main():
    assert FIT[-1] < TRAIN_RL[0] and TRAIN_RL[-1] < VALIDATE[0] < TEST[0][0]
    assert VALIDATE[-1] < TEST[0][0] and TEST[0][-1] < TEST[1][0]
    report = {"pairs": PAIRS, "costs": vars(COSTS), "stress_costs": vars(STRESS), "snapshots": {},
              "fit_days": [str(day) for day in FIT], "rl_days": [str(day) for day in TRAIN_RL],
              "validation_days": [str(day) for day in VALIDATE], "windows": []}
    with TestClient(create_app(Path(".local/research/market-cache.sqlite3"), serve_ui=False)) as client, threadpool_limits(limits=1):
        def load(period):
            rows = []
            for day in period:
                row = snapshot(client.app.state.market, day)
                report["snapshots"][str(day)] = row.digest
                rows.append(row)
                print("snapshot", day, len(row.labels), flush=True)
            return rows

        fit = load(FIT)
        x = [row for day in fit for row in day.features]
        y = [label for day in fit for label in day.labels]
        weights = LogisticRegression(C=.1).fit(x, y)
        scores = weights.predict_proba(x)[:, 1]
        thresholds = {coverage: float(np.quantile(scores, 1 - coverage)) for coverage in COVERAGES}
        report["fit"] = {"samples": len(y), "positive": sum(y), "thresholds": thresholds,
                         "intercept": weights.intercept_.tolist(), "coefficients": weights.coef_[0].tolist(),
                         "features": [item["name"] for item in fit[0].votes[0][PAIRS[0]]["specialists"]]
                         + ["trend_adx", "sell_share_centered"]}
        del fit
        checkpoints = dict.fromkeys(COVERAGES)
        plain = None
        for day in load(TRAIN_RL):
            state, _ = run(day, day.votes, "rl_flow", plain)
            plain = state["rl"]
            values = probabilities(day, weights)
            for coverage, threshold in thresholds.items():
                state, _ = run(day, select_entries(day, values, threshold), "rl_flow", checkpoints[coverage])
                checkpoints[coverage] = state["rl"]

        validation = load(VALIDATE)
        checks = {coverage: evaluate(validation, weights, threshold, checkpoints[coverage], plain)
                  for coverage, threshold in thresholds.items()}
        del validation
        allowed = [coverage for coverage in COVERAGES if checks[coverage]["filtered_rl"]["trades"] >= MIN_VALIDATION_TRADES]
        # If coverage is too low, keep the broadest candidate for diagnosis without endorsing it.
        selected = max(allowed, key=lambda coverage: (checks[coverage]["filtered_rl"]["precision"],
                                                      checks[coverage]["filtered_rl"]["net_cents"])) if allowed else max(COVERAGES)
        report.update(validation=checks, diagnostic_coverage=selected, eligible_on_validation=bool(allowed),
                      minimum_validation_trades=MIN_VALIDATION_TRADES)
        print("selected", selected, bool(allowed), checks[selected], flush=True)
        output = Path(".local/rl-ensemble-precision.json")
        for period in TEST:
            data = load(period)
            frozen = checkpoints[selected]
            window = {"dates": [str(day) for day in period],
                      "standard": evaluate(data, weights, thresholds[selected], frozen, plain),
                      "stress": evaluate(data, weights, thresholds[selected], frozen, plain, STRESS)}
            report["windows"].append(window)
            print("test", json.dumps(window), flush=True)
            del data
        save_report(report, output)


if __name__ == "__main__":
    main()
