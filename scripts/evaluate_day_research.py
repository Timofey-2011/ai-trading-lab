"""Chronological research on the ensemble's entry signals and simulated portfolios."""

from datetime import date
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab.main import create_app
from lab.market_day import DayStart, load_day, market_votes, step_day
from lab.market_features import market_indicators
from scripts.evaluate_day_exits import PAIRS


TRAIN = ("11-17", "11-18", "11-20", "11-21", "11-22", "11-23", "11-24", "11-25")
VALIDATION = ("11-26", "11-27", "11-28", "11-29", "12-01")
TEST = ("12-03", "12-05", "12-06", "12-08", "12-10")
HORIZONS = (3, 6, 12)
COVERAGE = (0.15, 0.30, 0.50)


def snapshot(market, day, *, horizons=HORIZONS, interval="5m"):
    config = DayStart(day=date.fromisoformat(f"2026-{day}"), budget=250_000, pairs=PAIRS,
                      interval=interval, request_id=uuid4())
    setup, candles = load_day(market, config)
    if setup["pairs"] != PAIRS:
        raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
    votes = []
    candidates = []
    fee = setup["fee_bps"] / 10_000
    for cursor in range(setup["count"]):
        index = setup["warmup"] + cursor
        today = {}
        for pair, bars in candles.items():
            observed = bars[:index + 1]
            vote = market_votes(observed, setup["interval"])
            today[pair] = vote
            if vote["vote"] != "up" or index + 1 + max(horizons) >= len(bars):
                continue
            indicators = market_indicators(observed)[-1]
            close = observed[-1]["close"]
            features = [vote["up"], vote["down"], *indicators,
                        *(close / observed[-1 - lag]["close"] - 1 for lag in (1, 3, 12)),
                        *[int(note["vote"] == "up") - int(note["vote"] == "down")
                          for note in vote["specialists"]]]
            entry = bars[index + 1]["open"]
            outcome = [(bars[index + 1 + horizon]["open"] * (1 - fee) / (entry * (1 + fee))) - 1
                       for horizon in horizons]
            candidates.append((cursor, pair, features, outcome))
        votes.append(today)
    print(setup["day"], len(candidates), setup["source"], "cached", setup["cached"], flush=True)
    return setup, candles, votes, candidates


def dataset(days):
    rows = [candidate for *_, candidates in days for candidate in candidates]
    return np.asarray([row[2] for row in rows]), np.asarray([row[3] for row in rows])


def replay(day, *, minimum_in=2, minimum_out=2, horizon=6, accepted=None, timed=False):
    setup, candles, history, _ = day
    state = {"cash": setup["budget"], "positions": {}, "orders": [], "fees": 0}
    for cursor, votes in enumerate(history):
        observed_votes = {}
        for pair, vote in votes.items():
            direction = vote["vote"]
            margin = abs(vote["up"] - vote["down"])
            if direction == "up" and (margin < minimum_in or (accepted is not None and (cursor, pair) not in accepted)):
                direction = "skip"
            if direction == "down" and (timed or margin < minimum_out):
                direction = "skip"
            observed_votes[pair] = {**vote, "vote": direction}
        state, _ = step_day({"setup": {**setup, "horizon": horizon}, "candles": candles,
                             "cursor": cursor, "state": state}, observed_votes=observed_votes)
    fills = state["fills"]
    return (state["equity"] - setup["budget"], state["fees"],
            sum(fill["side"] == "buy" for fill in fills),
            sum(fill["side"] == "sell" and fill["result"] > 0 for fill in fills))


def main():
    with TestClient(create_app()) as client:
        market = client.app.state.market
        train, validation, test = [[snapshot(market, day) for day in group] for group in (TRAIN, VALIDATION, TEST)]
    x_train, y_train = dataset(train)
    x_val, y_val = dataset(validation)
    x_test, y_test = dataset(test)
    print("sample_sizes", len(x_train), len(x_val), len(x_test))
    proposals = []
    for column, horizon in enumerate(HORIZONS):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
        model.fit(x_train, y_train[:, column] > 0)
        val_scores = model.predict_proba(x_val)[:, 1]
        for coverage in COVERAGE:
            threshold = np.quantile(val_scores, 1 - coverage)
            accepted = y_val[val_scores >= threshold, column]
            proposals.append((accepted.mean(), column, coverage, threshold, model))
        win = y_test[:, column] > 0
        print("all_candidates", horizon, int(win.sum()), len(win), "mean_bps", 10_000 * y_test[:, column].mean())

    val_mean, column, coverage, threshold, model = max(proposals, key=lambda proposal: proposal[0])
    predictions = model.predict_proba(x_test)[:, 1]
    returns = y_test[predictions >= threshold, column]
    print("selected", HORIZONS[column], coverage, "threshold", threshold, "val_mean_bps", 10_000 * val_mean,
          "test_correct", int((returns > 0).sum()), "test_taken", len(returns), "mean_bps", 10_000 * returns.mean())

    results = {}
    random_baseline = np.zeros((30, 4), dtype=int)
    random = np.random.default_rng(42)
    for day in test:
        setup, _, _, candidates = day
        features = [row[2] for row in candidates]
        accepted = {(cursor, pair) for (cursor, pair, _, _), score
                    in zip(candidates, model.predict_proba(features)[:, 1], strict=True) if score >= threshold}
        for name, config in (
            ("baseline", {}),
            ("strict_entry", {"minimum_in": 3}),
            ("strict_exit", {"minimum_out": 3}),
            ("strict_both", {"minimum_in": 3, "minimum_out": 3}),
            ("timer_only", {"timed": True}),
            ("same_horizon_no_gate", {"horizon": HORIZONS[column], "timed": True}),
            ("selected_gate", {"accepted": accepted, "horizon": HORIZONS[column], "timed": True}),
        ):
            outcome = replay(day, **config)
            print("portfolio", setup["day"], name, *outcome)
            results.setdefault(name, []).append(outcome)
        # Match the number of eligible candidates per day, with the same exit rules.
        eligible = [(cursor, pair) for cursor, pair, _, _ in candidates]
        for repeat in range(len(random_baseline)):
            sample = random.choice(len(eligible), size=len(accepted), replace=False)
            allowed = {eligible[index] for index in sample}
            random_baseline[repeat] += replay(day, accepted=allowed, horizon=HORIZONS[column], timed=True)
    for name, rows in results.items():
        print("total", name, np.asarray(rows).sum(axis=0).tolist(),
              "positive_days", sum(row[0] > 0 for row in rows))
    selected_total = sum(row[0] for row in results["selected_gate"])
    print("random_equal_candidates", "median", np.median(random_baseline, axis=0).tolist(),
          "worst_best_cents", int(random_baseline[:, 0].min()), int(random_baseline[:, 0].max()),
          "at_least_as_good", int((random_baseline[:, 0] >= selected_total).sum()), "runs", len(random_baseline))


if __name__ == "__main__":
    main()
