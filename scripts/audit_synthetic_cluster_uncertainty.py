"""Calibrate uncertainty estimates on artificial dependent observations.

Fixed design: 2,000 independent repetitions, 4/12/48/120 date groups, two
observed series per date and 12/120/600 rows per series. Gaussian hierarchical
variance is one, with known date, date-series, and independent components.
Compare nominal two-sided 95% t intervals using independent rows, date-series,
or dates. Power is estimated for an artificial mean shift of 0.10 units.
"""

from pathlib import Path

import numpy as np
from scipy.stats import t

from scripts.evaluate_walk_forward import save_report


REPETITIONS = 2000
SHIFT = .10
VARIANCES = {"independent": (0., 0., 1.), "weak": (.05, .10, .85), "strong": (.35, .15, .50)}


def diagnostics(mean, standard_error, degrees, true_standard_error):
    critical = t.ppf(.975, degrees)
    radius = critical * standard_error
    false_reject = np.abs(mean) > radius
    return {"coverage_95": float(np.mean(~false_reject)),
            "false_positive_rate": float(np.mean(false_reject)),
            "power_at_artificial_shift_0_10": float(np.mean(np.abs(mean + SHIFT) > radius)),
            "mean_estimated_se": float(standard_error.mean()),
            "se_ratio_to_known_truth": float(standard_error.mean() / true_standard_error)}


def experiment(rng, days, rows_per_series, variances):
    date_var, series_var, residual_var = variances
    # Gaussian sufficient statistics avoid allocating every artificial row.
    date_effects = rng.normal(0, np.sqrt(date_var), (REPETITIONS, days, 1))
    series_effects = rng.normal(0, np.sqrt(series_var), (REPETITIONS, days, 2))
    residual_means = rng.normal(0, np.sqrt(residual_var / rows_per_series), (REPETITIONS, days, 2))
    pair_means = date_effects + series_effects + residual_means
    date_means = pair_means.mean(axis=2)
    mean = date_means.mean(axis=1)
    n = days * 2 * rows_per_series
    within_sum_squares = residual_var * rng.chisquare(2 * days * (rows_per_series - 1), REPETITIONS)
    between_sum_squares = rows_per_series * ((pair_means - mean[:, None, None]) ** 2).sum(axis=(1, 2))
    naive_se = np.sqrt((within_sum_squares + between_sum_squares) / ((n - 1) * n))
    pair_se = pair_means.reshape(REPETITIONS, -1).std(axis=1, ddof=1) / np.sqrt(days * 2)
    day_se = date_means.std(axis=1, ddof=1) / np.sqrt(days)
    true_se = np.sqrt((date_var + series_var / 2 + residual_var / (2 * rows_per_series)) / days)
    return {"known_standard_error": float(true_se),
            "rows_as_independent": diagnostics(mean, naive_se, n - 1, true_se),
            "date_series_as_independent": diagnostics(mean, pair_se, days * 2 - 1, true_se),
            "date_groups": diagnostics(mean, day_se, days - 1, true_se)}


def main():
    rng = np.random.default_rng(20261231)
    results = {}
    for label, variances in VARIANCES.items():
        results[label] = {}
        for days in (4, 12, 48, 120):
            results[label][str(days)] = {}
            for rows in (12, 120, 600):
                results[label][str(days)][str(rows)] = experiment(rng, days, rows, variances)
    save_report({"design": __doc__, "variance_components": VARIANCES, "repetitions": REPETITIONS,
                 "results": results, "scope": "Artificial independent Gaussian date groups; parameters not estimated from market data."},
                Path(".local/synthetic-cluster-uncertainty-audit.json"))
    for days in (4, 12, 48, 120):
        for rows in (12, 600):
            result = results["strong"][str(days)][str(rows)]
            print(days, rows, {key: round(result[key]["coverage_95"] * 100, 2) for key in (
                "rows_as_independent", "date_series_as_independent", "date_groups")},
                  "date power", round(result["date_groups"]["power_at_artificial_shift_0_10"] * 100, 2))


if __name__ == "__main__":
    main()
