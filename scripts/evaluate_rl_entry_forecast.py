"""Compare RL entry policies with a fixed exit and chronologically calibrated forecasts."""

from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lab.main import create_app
from lab.research_archive import ROOT
from lab.walk_forward import bootstrap_days
from scripts.evaluate_agent_weights import TEST as WEIGHTS_WINDOWS
from scripts.evaluate_day_rl import replay
from scripts.evaluate_net_return import COSTS, PAIRS, STRESS, predict, reframe
from scripts.evaluate_rebound_confirmation import VALIDATION
from scripts.evaluate_walk_forward import load_snapshot, save_report


HORIZON = 6
TRAIN = tuple(day for window in WEIGHTS_WINDOWS for day in window)
TEST = (
    tuple(date(2026, 8, day) for day in (3, 7, 11, 16, 22, 29)),
    tuple(date(2026, 9, day) for day in (1, 4, 8, 12, 20, 26)),
)


def timer_votes(day, forecast=None, cuts=None):
    rows = []
    cutoff = day.setup["count"] - HORIZON - 1
    for cursor, votes in enumerate(day.votes):
        standardized = {}
        for column, pair in enumerate(day.candles):
            entry = cursor < cutoff and votes[pair]["vote"] == "up"
            vote = {**votes[pair], "vote": "up" if entry else "skip",
                    "up": 3 if entry else 0, "down": 0}
            if entry and forecast is not None:
                # The cut points are fixed before the RL training and test periods.
                estimate = float(forecast[cursor, column])
                vote["expected_net_band"] = int(estimate > cuts[0]) + int(estimate > cuts[1])
            standardized[pair] = vote
        rows.append(standardized)
    return rows


def matched_entries(day, plain, enriched):
    """Weight both policies equally within hours where both made an entry."""
    columns = {pair: index for index, pair in enumerate(day.candles)}
    by_policy = []
    for state in (plain, enriched):
        groups = defaultdict(list)
        for fill in state["fills"]:
            if fill["side"] == "buy":
                entry = (fill["at"] - day.setup["start"]) // 300
                pair = fill["pair"]
                groups[pair, entry // 12].append(float(day.entry_returns[entry - 1, columns[pair]] * 10_000))
        by_policy.append(groups)
    left, right = by_policy
    count = 0
    plain_bps = enriched_bps = 0.0
    for group in sorted(left.keys() & right.keys()):
        weight = min(len(left[group]), len(right[group]))
        count += weight
        plain_bps += weight * mean(left[group])
        enriched_bps += weight * mean(right[group])
    return count, plain_bps, enriched_bps


def main():
    assert TRAIN[-1] < VALIDATION[0] and VALIDATION[-1] < TEST[0][0] and TEST[0][-1] < TEST[1][0]
    archive = {}
    with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client, threadpool_limits(limits=1):
        def load(dates):
            days = []
            for date_ in dates:
                data, _ = load_snapshot(client.app.state.market, date_, PAIRS, COSTS)
                archive[date_.isoformat()] = data.provenance["minutes_sha256"]
                days.append(reframe(data, HORIZON, COSTS))
                print("snapshot", date_, flush=True)
            return days

        training = load(TRAIN)
        features, labels = [], []
        for day in training:
            up = np.array([[day.votes[cursor][pair]["vote"] == "up" for pair in day.candles]
                           for cursor in range(day.setup["count"])])
            mask = up & np.isfinite(day.entry_returns)
            features.extend(day.features[mask])
            labels.extend(day.entry_returns[mask] * 10_000)
        model = make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(features, labels)
        cuts = np.quantile(model.predict(features), [1 / 3, 2 / 3]).tolist()
        del training
        checkpoints = {False: None, True: None}
        for day in load(VALIDATION):
            forecasts = predict(model, "ridge", day)
            for enriched, checkpoint in checkpoints.items():
                votes = timer_votes(day, forecasts, cuts) if enriched else timer_votes(day)
                state, _ = replay(day.setup, day.candles, votes, "rl", checkpoint)
                checkpoints[enriched] = state["rl"]

        report = {"train_dates": [day.isoformat() for day in TRAIN],
                  "rl_training_dates": [day.isoformat() for day in VALIDATION],
                  "train_samples": len(labels), "score_cuts_bps": cuts, "snapshots": archive,
                  "holding_bars": HORIZON, "pairs": PAIRS, "costs": vars(COSTS), "higher_costs": vars(STRESS),
                  "windows": []}
        for dates in TEST:
            stats = defaultdict(list)
            matches = defaultdict(list)
            for day in load(dates):
                forecasts = predict(model, "ridge", day)
                observations = {False: timer_votes(day), True: timer_votes(day, forecasts, cuts)}
                stress_setup = reframe(day, HORIZON, STRESS).setup
                for policy in ("rl", "rl_frozen"):
                    states = {}
                    for enriched, votes in observations.items():
                        key = f"{policy}_{'meta' if enriched else 'plain'}"
                        checkpoint = checkpoints[enriched] if policy == "rl_frozen" else None
                        states[enriched], result = replay(day.setup, day.candles, votes, policy, checkpoint)
                        _, stress = replay(stress_setup, day.candles, votes, policy, checkpoint)
                        stats[key].append({**result, "higher_costs_net_cents": stress["net_cents"]})
                    matches[policy].append(matched_entries(day, states[False], states[True]))
            summary = {}
            for policy, rows in stats.items():
                summary[policy] = {key: sum(row[key] for row in rows)
                                   for key in ("net_cents", "trades", "higher_costs_net_cents")}
                summary[policy]["mean_day_ci95_cents"] = bootstrap_days([row["net_cents"] for row in rows])
            for policy, values in matches.items():
                count, plain_bps, enriched_bps = map(sum, zip(*values, strict=True))
                summary[policy + "_matched"] = {"entries_per_policy": count,
                                                  "plain_bps": plain_bps / count if count else None,
                                                  "meta_bps": enriched_bps / count if count else None}
            window = {"dates": [day.isoformat() for day in dates], "summary": summary}
            report["windows"].append(window)
            save_report(report, Path(".local/rl-entry-forecast.json"))
            print("holdout", window, flush=True)


if __name__ == "__main__":
    main()
