"""Compare direct net-return ranking against voting with the same RL and fixed exit."""

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lab.main import create_app
from scripts.evaluate_rl_ensemble_precision import (
    COSTS, FIT, PAIRS, STRESS, TRAIN_RL, dates, run, snapshot, summarize,
)
from scripts.evaluate_walk_forward import save_report


VALIDATE = dates(10, (3, 12, 22))
TEST = dates(12, (8, 9, 10, 11, 12))


def training_targets(day):
    warmup = day.setup["warmup"]
    horizon = day.setup["horizon"]
    factor = COSTS.return_factor()
    targets = []
    for cursor, pair in day.candidates:
        bars = day.candles[pair]
        entry = cursor + warmup + 1
        targets.append(10_000 * (bars[entry + horizon]["open"] / bars[entry]["open"] * factor - 1))
    return targets


def fit_ranker(days):
    features, labels = [], []
    voting_count = 0
    for day in days:
        features.extend(day.features)
        labels.extend(training_targets(day))
        voting_count += sum(day.votes[cursor][pair]["vote"] == "up" for cursor, pair in day.candidates)
    model = make_pipeline(StandardScaler(), Ridge(alpha=150)).fit(features, labels)
    coverage = voting_count / len(labels)
    threshold = float(np.quantile(model.predict(features), 1 - coverage))
    return model, threshold, len(labels), coverage


def signals(day, model, threshold):
    estimates = dict(zip(day.candidates, model.predict(day.features), strict=True))
    voting, ranked = [], []
    for cursor, votes in enumerate(day.votes):
        baseline = {pair: {**vote, "vote": "skip"} if vote["vote"] == "down" else vote
                    for pair, vote in votes.items()}
        selected = {}
        for pair, vote in baseline.items():
            score = estimates.get((cursor, pair))
            if score is not None and score >= threshold:
                selected[pair] = {**vote, "vote": "up", "entry_score_bps": float(score),
                                  "expected_net_bps": float(score)}
            else:
                selected[pair] = {**vote, "vote": "skip"}
        voting.append(baseline)
        ranked.append(selected)
    return voting, ranked


def assess(days, model, threshold, checkpoints, costs=COSTS):
    outcomes = {name: [] for name in ("voting", "voting_rl", "ranking", "ranking_rl")}
    proposals = dict(voting=0, ranking=0, ranking_without_vote=0)
    for day in days:
        voting, ranked = signals(day, model, threshold)
        for votes, scores in zip(voting, ranked, strict=True):
            proposals["voting"] += sum(vote["vote"] == "up" for vote in votes.values())
            proposals["ranking"] += sum(vote["vote"] == "up" for vote in scores.values())
            proposals["ranking_without_vote"] += sum(vote["vote"] == "up" and votes[pair]["vote"] != "up"
                                                    for pair, vote in scores.items())
        for name, votes, policy, source in (
            ("voting", voting, "ensemble", None), ("voting_rl", voting, "rl_frozen", checkpoints[0]),
            ("ranking", ranked, "ensemble", None), ("ranking_rl", ranked, "rl_frozen", checkpoints[1]),
        ):
            _, outcome = run(day, votes, policy, source, costs)
            outcomes[name].append(outcome)
    return {"proposals": proposals, "outcomes": {name: summarize(rows) for name, rows in outcomes.items()}}


def main():
    assert FIT[-1] < TRAIN_RL[0] and TRAIN_RL[-1] < VALIDATE[0] and VALIDATE[-1] < TEST[0]
    report = {"fit_dates": [str(day) for day in FIT], "rl_dates": [str(day) for day in TRAIN_RL],
              "validation_dates": [str(day) for day in VALIDATE], "test_dates": [str(day) for day in TEST],
              "pairs": PAIRS, "costs": vars(COSTS), "stress_costs": vars(STRESS), "snapshots": {},
              "entry_allocation_pct": 20}
    with TestClient(create_app(Path(".local/research/market-cache.sqlite3"), serve_ui=False)) as client, threadpool_limits(limits=1):
        def load(period):
            for date in period:
                day = snapshot(client.app.state.market, date, include_all_entries=True)
                day.setup["entry_allocation_pct"] = report["entry_allocation_pct"]
                report["snapshots"][str(date)] = day.digest
                print("snapshot", date, flush=True)
                yield day

        model, threshold, samples, coverage = fit_ranker(load(FIT))
        report.update(fit_samples=samples, fit_voting_coverage=coverage, threshold_bps=threshold)
        checkpoints = [None, None]
        for day in load(TRAIN_RL):
            for index, votes in enumerate(signals(day, model, threshold)):
                state, _ = run(day, votes, "rl", checkpoints[index])
                checkpoints[index] = state["rl"]
        report["validation"] = assess(load(VALIDATE), model, threshold, checkpoints)
        test = list(load(TEST))
        report["test"] = assess(test, model, threshold, checkpoints)
        report["stress"] = assess(test, model, threshold, checkpoints, STRESS)
        save_report(report, Path(".local/ranked-entry-rl.json"))
        print(json.dumps({key: report[key] for key in ("validation", "test", "stress")}), flush=True)


if __name__ == "__main__":
    main()
