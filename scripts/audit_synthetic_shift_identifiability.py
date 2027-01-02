"""Controlled educational test of observationally equivalent degradation mechanisms.

Fixed design: 500 independent repetitions, 1000 samples per phase. A known
Gaussian latent process yields a binary outcome. In one test world its latent
association halves; in another the association remains unchanged but a noisy
standardized observation halves the observable association. The distributions
of the observable input and binary outcome are mathematically identical in
the two worlds. An optional second independent measurement is available only
in the artificial instrument-control comparison.
"""

from pathlib import Path

import numpy as np
from scipy.special import ndtr

from scripts.evaluate_walk_forward import save_report


REPETITIONS = 500
COUNT = 1000
BASE_ASSOCIATION = .60
SECOND_SENSOR_RELIABILITY = .80


def sample(rng, mode):
    state = rng.normal(size=COUNT)
    outcome_noise = rng.normal(size=COUNT)
    sensor_noise = rng.normal(size=COUNT)
    second_noise = rng.normal(size=COUNT)
    association = BASE_ASSOCIATION / 2 if mode == "conditional_change" else BASE_ASSOCIATION
    reliability = .50 if mode == "measurement_change" else 1.
    observed = reliability * state + np.sqrt(1 - reliability**2) * sensor_noise
    second = SECOND_SENSOR_RELIABILITY * state + np.sqrt(1 - SECOND_SENSOR_RELIABILITY**2) * second_noise
    outcome = association * state + np.sqrt(1 - association**2) * outcome_noise > 0
    return observed, second, outcome


def summarize(x, second, y, baseline_correlation):
    # Known baseline Gaussian conditional probability, frozen for all test worlds.
    probability = ndtr(BASE_ASSOCIATION * x / np.sqrt(1 - BASE_ASSOCIATION**2))
    observed_corr = float(np.corrcoef(x, y)[0, 1])
    second_corr = float(np.corrcoef(x, second)[0, 1])
    observed_only = "stable" if observed_corr > .75 * baseline_correlation else "ambiguous"
    with_instrument = observed_only if observed_only == "stable" else (
        "measurement_change" if second_corr < .60 else "conditional_change")
    return {"input_mean": float(x.mean()), "input_std": float(x.std()), "outcome_rate": float(y.mean()),
            "observed_input_outcome_correlation": observed_corr, "independent_sensor_correlation": second_corr,
            "frozen_accuracy": float(np.mean((probability >= .5) == y)),
            "frozen_brier": float(np.mean((probability - y) ** 2)),
            "observed_only_diagnosis": observed_only, "instrument_diagnosis": with_instrument}


def main():
    rng = np.random.default_rng(20261230)
    results = {mode: [] for mode in ("stable", "conditional_change", "measurement_change")}
    for _ in range(REPETITIONS):
        x, _, y = sample(rng, "stable")
        baseline_correlation = np.corrcoef(x, y)[0, 1]
        for mode in results:
            results[mode].append(summarize(*sample(rng, mode), baseline_correlation))
    output = {}
    for mode, rows in results.items():
        metrics = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if not key.endswith("diagnosis")}
        for key in ("observed_only_diagnosis", "instrument_diagnosis"):
            values = [row[key] for row in rows]
            metrics[key] = {label: values.count(label) for label in sorted(set(values))}
        output[mode] = metrics
    report = {"design": __doc__, "results": output, "scope": "Artificial observational equivalence. No inference about the cause of market forecast errors."}
    save_report(report, Path(".local/synthetic-shift-identifiability-audit.json"))
    for mode, row in output.items():
        print(mode, row)


if __name__ == "__main__":
    main()
