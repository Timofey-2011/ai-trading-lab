"""Controlled educational comparison of calibration, discrimination and accuracy.

Fixed design: 30 independent repetitions, 20,000 artificial binary outcomes per
repetition. Four equally likely observed groups have known probabilities
0.20/0.35/0.65/0.80. Compare exact probabilities, overconfident probabilities
with identical class decisions, and calibrated but uninformative constant
probabilities. An independent-label control has probability 0.50 in every group.
No model fitting or historical market data is involved.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.evaluate_walk_forward import save_report


PROBABILITIES = np.array([.20, .35, .65, .80])
OVERCONFIDENT = np.array([.03, .15, .85, .97])
REPETITIONS = 30
COUNT = 20_000


def metrics(y, probability):
    prediction = probability >= .5
    brier = float(np.mean((probability - y) ** 2))
    logloss = float(-np.mean(y * np.log(probability) + (~y) * np.log1p(-probability)))
    accuracy = float(np.mean(prediction == y))
    balanced = float((np.mean(prediction[y]) + np.mean(~prediction[~y])) / 2)
    baseline = float(y.mean())
    uncertainty = baseline * (1 - baseline)
    reliability = resolution = 0.
    for value in np.unique(probability):
        selected = probability == value
        weight = selected.mean()
        observed = y[selected].mean()
        reliability += weight * (value - observed) ** 2
        resolution += weight * (observed - baseline) ** 2
    return {"accuracy": accuracy, "balanced_accuracy": balanced,
            "brier": brier, "logloss": logloss, "roc_auc": float(roc_auc_score(y, probability)),
            "brier_reliability_error": float(reliability), "brier_resolution": float(resolution),
            "brier_uncertainty": float(uncertainty)}


def main():
    rng = np.random.default_rng(20261230)
    results = defaultdict(list)
    for _ in range(REPETITIONS):
        group = rng.integers(4, size=COUNT)
        outcome = rng.random(COUNT) < PROBABILITIES[group]
        null_outcome = rng.random(COUNT) < .5
        constant = np.full(COUNT, .5)
        results["known_calibrated"].append(metrics(outcome, PROBABILITIES[group]))
        results["same_direction_overconfident"].append(metrics(outcome, OVERCONFIDENT[group]))
        results["calibrated_constant"].append(metrics(outcome, constant))
        results["null_nonconstant"].append(metrics(null_outcome, PROBABILITIES[group]))
        results["null_constant"].append(metrics(null_outcome, constant))
    aggregate = {name: {metric: float(np.mean([row[metric] for row in rows])) for metric in rows[0]}
                 for name, rows in results.items()}
    report = {"design": __doc__, "results": aggregate,
              "scope": "Artificial independent labels. Reliability and resolution are calculated over exact discrete forecast values. No real market performance estimate."}
    save_report(report, Path(".local/synthetic-calibration-metrics-audit.json"))
    for name, row in aggregate.items():
        print(name, row)


if __name__ == "__main__":
    main()
