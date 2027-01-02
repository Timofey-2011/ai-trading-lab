"""Controlled educational test of redundant and complementary measurements.

Fixed design: 30 independent repetitions of 20,000 artificial outcomes. Both
second measurements have population correlation 0.80 with the first observed
measurement. One is conditionally redundant; the other observes part of the
latent residual. Exact Gaussian conditional probabilities are known. Compare
matched outcomes by Brier, log loss and classification accuracy. This is a
negative and positive control for an incremental-information diagnostic.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from scripts.evaluate_walk_forward import save_report


BASE_ASSOCIATION = .5
SOURCE_CORRELATION = .8
RESIDUAL_ASSOCIATION = .25
REPETITIONS = 30
COUNT = 20_000


def metrics(y, probability):
    probability = np.clip(probability, 1e-12, 1 - 1e-12)
    return {"brier": float(np.mean((probability - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(probability) + (~y) * np.log1p(-probability))),
            "accuracy": float(np.mean((probability >= .5) == y))}


def sample(rng, residual_association):
    first = rng.normal(size=COUNT)
    residual = rng.normal(size=COUNT)
    noise = rng.normal(size=COUNT)
    scale = np.sqrt(1 - BASE_ASSOCIATION**2)
    latent = BASE_ASSOCIATION * first + scale * residual
    outcome = latent > 0
    second_residual = residual_association * residual + np.sqrt(1 - residual_association**2) * noise
    second = SOURCE_CORRELATION * first + np.sqrt(1 - SOURCE_CORRELATION**2) * second_residual
    baseline = ndtr(BASE_ASSOCIATION * first / scale)
    augmented = ndtr((BASE_ASSOCIATION * first + scale * residual_association * second_residual)
                     / (scale * np.sqrt(1 - residual_association**2)))
    base_scores = metrics(outcome, baseline)
    augmented_scores = metrics(outcome, augmented)
    return {"source_correlation": float(np.corrcoef(first, second)[0, 1]),
            "baseline": base_scores, "augmented": augmented_scores,
            "brier_improvement": base_scores["brier"] - augmented_scores["brier"],
            "logloss_improvement": base_scores["logloss"] - augmented_scores["logloss"],
            "accuracy_improvement": augmented_scores["accuracy"] - base_scores["accuracy"]}


def main():
    rng = np.random.default_rng(20261230)
    trials = defaultdict(list)
    for _ in range(REPETITIONS):
        trials["redundant"].append(sample(rng, 0.))
        trials["complementary"].append(sample(rng, RESIDUAL_ASSOCIATION))
    result = {}
    for name, rows in trials.items():
        result[name] = {field: float(np.mean([row[field] for row in rows])) for field in (
            "source_correlation", "brier_improvement", "logloss_improvement", "accuracy_improvement")}
        for model in ("baseline", "augmented"):
            result[name][model] = {metric: float(np.mean([row[model][metric] for row in rows])) for metric in rows[0][model]}
        result[name]["positive_logloss_repetitions"] = sum(row["logloss_improvement"] > 1e-12 for row in rows)
    save_report({"design": __doc__, "results": result, "scope": "Artificial independent Gaussian observations. No historical market or portfolio prediction."},
                Path(".local/synthetic-incremental-information-audit.json"))
    print(result)


if __name__ == "__main__":
    main()
