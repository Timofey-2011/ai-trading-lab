"""Test virtual entries screened by net expected return on a chronological split."""

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab.main import create_app
from scripts.evaluate_day_research import dataset, replay, snapshot


TRAIN = ("10-12", "10-15", "10-18", "10-21", "10-24", "10-27")
VALIDATION = ("10-28", "10-30", "11-01", "11-03", "11-05")
TEST = ("11-06", "11-08", "11-10", "11-12", "11-14", "11-16")
HORIZON = 6
BUFFERS_BPS = (0, 5, 10)
RANDOM_REPEATS = 30


def train_models(days):
    models = []
    for left_out in range(3):
        x, y = dataset([day for index, day in enumerate(days) if index // 2 != left_out])
        model = make_pipeline(StandardScaler(), Ridge(alpha=60.0))
        model.fit(x, y[:, 0])
        models.append(model)
    return models


def conservative_scores(models, features):
    predictions = np.asarray([model.predict(features) for model in models])
    return predictions.mean(axis=0) - predictions.std(axis=0)


def accepted_at(day, buffer_bps):
    return {key for key, score in day.items() if score > buffer_bps / 10_000}


def score_day(models, day):
    candidates = day[-1]
    if not candidates:
        return {}
    scores = conservative_scores(models, [row[2] for row in candidates])
    return {(cursor, pair): score for (cursor, pair, _, _), score in zip(candidates, scores, strict=True)}


def with_fixed_exit(day, allowed):
    return replay(day, accepted=allowed, horizon=HORIZON, timed=True)


def main():
    with TestClient(create_app()) as client:
        market = client.app.state.market
        training = [snapshot(market, day, horizons=(HORIZON,)) for day in TRAIN]
        validation = [snapshot(market, day, horizons=(HORIZON,)) for day in VALIDATION]
        models = train_models(training)
        validation_scores = [score_day(models, day) for day in validation]
        proposals = []
        for buffer in BUFFERS_BPS:
            allowed = [accepted_at(scores, buffer) for scores in validation_scores]
            outcomes = [with_fixed_exit(day, keys) for day, keys in zip(validation, allowed, strict=True)]
            total = np.sum(outcomes, axis=0)
            print("validation", buffer, sum(map(len, allowed)), total.tolist(), flush=True)
            if total[2] > 0:
                proposals.append((total[0], buffer))
        if not proposals:
            print("no_active_validation_policy", flush=True)
        validation_result, buffer = max(proposals, default=(0, BUFFERS_BPS[0]))
        print("selected", buffer, "validation_result_cents", validation_result,
              "cash_beaten", validation_result > 0, flush=True)
        test = [snapshot(market, day, horizons=(HORIZON,)) for day in TEST]

    totals = {}
    random_trials = np.zeros((RANDOM_REPEATS, 4), dtype=int)
    rng = np.random.default_rng(42)
    good_candidates = selected_candidates = 0
    print("sample_sizes", *[sum(len(day[-1]) for day in days) for days in (training, validation, test)])
    for day in test:
        setup, _, _, candidates = day
        scores = score_day(models, day)
        accepted = accepted_at(scores, buffer)
        eligible = list(scores)
        selected_candidates += len(accepted)
        good_candidates += sum(outcome[0] > 0 for cursor, pair, _, outcome in candidates if (cursor, pair) in accepted)
        comparisons = {
            "ensemble": replay(day),
            "same_exit_no_filter": with_fixed_exit(day, set(eligible)),
            "expected_return": with_fixed_exit(day, accepted),
            "cash": with_fixed_exit(day, set()),
        }
        for policy, stats in comparisons.items():
            totals.setdefault(policy, []).append(stats)
        print("day", setup["day"], "accepted", len(accepted), "eligible", len(eligible), comparisons)
        for trial in range(RANDOM_REPEATS):
            indices = rng.choice(len(eligible), size=len(accepted), replace=False)
            random_trials[trial] += with_fixed_exit(day, {eligible[index] for index in indices})

    for policy, rows in totals.items():
        print("total", policy, np.sum(rows, axis=0).tolist(), "positive_days", sum(row[0] > 0 for row in rows))
    expected_result = sum(row[0] for row in totals["expected_return"])
    print("selected_candidates", good_candidates, selected_candidates)
    print("random_equal_candidates", "median", np.median(random_trials, axis=0).tolist(),
          "worst_best_cents", int(random_trials[:, 0].min()), int(random_trials[:, 0].max()),
          "at_least_as_good", int((random_trials[:, 0] >= expected_result).sum()), "runs", RANDOM_REPEATS)


if __name__ == "__main__":
    main()
