"""Controlled educational experiment: mixture forecasts versus a single Gaussian.

Frozen design: four observable categories, three latent outcomes, 2,000 training
and 10,000 independent test observations per repetition, eight seeds. Both
models share the observed category. The mixture may use generator scenario
labels in training only. Primary metric: test negative log likelihood; secondary
metrics: sign Brier score and accuracy. A collapsed-mixture control checks whether
extra model complexity helps when all scenario distributions are identical.
"""

from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from scripts.evaluate_walk_forward import save_report


WEIGHTS = np.array([[.15, .55, .30], [.65, .25, .10],
                    [.10, .25, .65], [.35, .30, .35]])
MEANS = np.array([-2.2, 0., 2.2])
SCALES = np.array([.65, .55, .65])


def sample(rng, size, collapsed):
    groups = rng.integers(len(WEIGHTS), size=size)
    scenarios = (rng.random(size)[:, None] > WEIGHTS[groups].cumsum(axis=1)).sum(axis=1)
    if collapsed:
        values = rng.normal(0., 1., size=size)
    else:
        values = rng.normal(MEANS[scenarios], SCALES[scenarios])
    return groups, scenarios, values


def scores(values, log_density, probability):
    positive = values > 0
    return {"negative_log_likelihood": float(-log_density.mean()),
            "sign_brier": float(np.mean((probability - positive) ** 2)),
            "sign_accuracy": float(np.mean((probability >= .5) == positive))}


def run(seed, collapsed):
    rng = np.random.default_rng(seed)
    group, scenario, values = sample(rng, 2000, collapsed)
    test_group, _, test = sample(rng, 10000, collapsed)
    density_single = np.empty(len(test))
    density_mixture = np.empty(len(test))
    sign_single = np.empty(len(test))
    sign_mixture = np.empty(len(test))
    for k in range(len(WEIGHTS)):
        training = values[group == k]
        selected = test_group == k
        mean, scale = training.mean(), training.std()
        density_single[selected] = norm.logpdf(test[selected], mean, scale)
        sign_single[selected] = norm.cdf(mean / scale)
        parts = [values[(group == k) & (scenario == s)] for s in range(len(MEANS))]
        weights = np.array([len(part) for part in parts], dtype=float) / len(training)
        means = np.array([part.mean() for part in parts])
        scales = np.array([part.std() for part in parts])
        density_mixture[selected] = logsumexp(
            norm.logpdf(test[selected, None], means, scales) + np.log(weights), axis=1)
        sign_mixture[selected] = weights @ norm.cdf(means / scales)
    return {"single": scores(test, density_single, sign_single),
            "mixture": scores(test, density_mixture, sign_mixture)}


def main():
    report = {}
    for name, collapsed in (("competing_scenarios", False), ("collapsed_control", True)):
        repetitions = [run(seed, collapsed) for seed in range(3100, 3108)]
        summary = {model: {metric: float(np.mean([row[model][metric] for row in repetitions]))
                           for metric in repetitions[0][model]} for model in repetitions[0]}
        summary["paired_nll_gain_repetitions"] = [row["single"]["negative_log_likelihood"] -
                                                  row["mixture"]["negative_log_likelihood"] for row in repetitions]
        report[name] = summary
    result = {"design": __doc__, "weights": WEIGHTS.tolist(), "means": MEANS.tolist(),
              "scales": SCALES.tolist(), "results": report,
              "scope": "Artificial independent samples; scenario labels are supplied by the generator only during training. No historical market or portfolio evaluation."}
    save_report(result, Path(".local/synthetic-competing-scenarios.json"))
    print(report)


if __name__ == "__main__":
    main()
