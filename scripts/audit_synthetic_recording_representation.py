"""Controlled educational experiment on representation-dependent observations.

Fixed design: 12 repetitions, 5,000 training and 12,000 test observations per
condition. A latent artificial activity variable generates two Poisson counts.
One observation channel records groups and a variable number of rows per group.
Train fixed classifiers on stable measurements, then change only group size,
group retention, or both. Target is whether latent artificial activity is
positive. No real market prices, directions, financial or execution decisions.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_walk_forward import save_report


REPETITIONS = 12
CONDITIONS = {"stable": (8., 1.), "smaller_groups": (3., 1.),
              "missing_groups": (8., .5), "combined": (3., .5)}


def sample(rng, n, group_size, retention):
    state = rng.normal(size=n)
    reference = rng.poisson(np.exp(2.5+.45*state))
    full_groups = rng.poisson(np.exp(3.+.80*state))
    groups = rng.binomial(full_groups, retention)
    rows = groups + rng.poisson(groups*(group_size-1))
    features = {"reference_only": np.log1p(reference[:, None]),
                "reference_plus_rows": np.log1p(np.column_stack((reference, rows))),
                "reference_plus_groups": np.log1p(np.column_stack((reference, groups)))}
    return features, state > 0


def score(y, p):
    return {"brier": float(np.mean((p-y)**2)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p>=.5))}


def main():
    rng = np.random.default_rng(20261230)
    trials = defaultdict(list)
    for _ in range(REPETITIONS):
        training, y = sample(rng, 5000, *CONDITIONS["stable"])
        models = {name: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(x, y)
                  for name, x in training.items()}
        for condition, configuration in CONDITIONS.items():
            testing, actual = sample(rng, 12000, *configuration)
            trials[condition].append({name: score(actual, models[name].predict_proba(x)[:, 1]) for name, x in testing.items()})
    results = {condition: {model: {key: float(np.mean([row[model][key] for row in rows])) for key in metrics}
                           for model, metrics in rows[0].items()} for condition, rows in trials.items()}
    save_report({"design": __doc__, "conditions": CONDITIONS, "results": results,
                 "scope": "Artificial latent activity classification with explicitly selected count-channel distortions. No inference about historical markets."},
                Path(".local/synthetic-recording-representation-audit.json"))
    for condition, row in results.items():
        print(condition, {name: {key: round(value, 4) for key, value in metrics.items()} for name, metrics in row.items()})


if __name__ == "__main__":
    main()
