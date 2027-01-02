"""Educational finite-population calibration audit under selective missingness.

Fixed independent artificial cohorts, three outcome mechanisms and three
retention patterns. Within each of five probability bins, draw a uniform
random sample without replacement at budgets 5%, 10%, 20% of observations.
Invert hypergeometric tails (Bonferroni across five bins), then intersect with
deterministic bounds from all observed labels. Primary criterion at 20% audit:
at least 95% simultaneous empirical coverage and at least 20% relative width
reduction for each retention pattern in each cohort, pooling the three
mechanisms. No financial or historical data.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import hypergeom
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_missingness_identification import RETENTION, SCENARIOS, bound
from scripts.audit_synthetic_temporal_diagnostics import BLOCK_SIZE, sample
from scripts.evaluate_walk_forward import save_report


REPEATS = 60
BUDGETS = (.05, .1, .2)
TAIL_ALPHA = .05 / (2 * 5)


def random_interval(population, sampled, positive):
    options = np.arange(positive, population - sampled + positive + 1)
    lower_tail = hypergeom.cdf(positive, population, options, sampled)
    upper_tail = hypergeom.sf(positive - 1, population, options, sampled)
    valid = options[(lower_tail >= TAIL_ALPHA) & (upper_tail >= TAIL_ALPHA)]
    if not len(valid):
        raise RuntimeError('Empty hypergeometric interval')
    return valid[0] / population, valid[-1] / population


def evaluate(model, rng, scenario, retention):
    observed, labels, _ = sample(rng, scenario)
    tail = slice(-8 * BLOCK_SIZE, None)
    y = labels[tail]
    p = expit(model.decision_function(observed[tail, None]))
    retained = rng.random(len(y)) < np.where(y, retention[0], retention[1])
    return audit_labels(rng, y, p, retained)


def audit_labels(rng, y, p, retained):
    """Apply the fixed random audit to an artificial finite population."""
    bins = np.minimum((p * 5).astype(int), 4)
    output = {str(budget): {'coverage': True, 'width': 0., 'audited': 0} for budget in BUDGETS}
    unrestricted = 0.
    for k in range(5):
        indices = np.flatnonzero(bins == k)
        n = len(indices)
        if not n:
            continue
        local_y = y[indices]
        visible = retained[indices]
        prior = bound(n, int((visible & local_y).sum()), int((visible & ~local_y).sum()), None)
        weight = n / len(y)
        unrestricted += weight * (prior[1] - prior[0])
        randomized = rng.permutation(n)
        actual = local_y.mean()
        for budget in BUDGETS:
            m = max(1, int(np.ceil(n * budget)))
            selected = randomized[:m]
            interval = random_interval(n, m, int(local_y[selected].sum()))
            combined = visible.copy()
            combined[selected] = True
            exact = bound(n, int((combined & local_y).sum()), int((combined & ~local_y).sum()), None)
            low, high = max(interval[0], exact[0]), min(interval[1], exact[1])
            row = output[str(budget)]
            row['coverage'] &= bool(low - 1e-12 <= actual <= high + 1e-12)
            row['width'] += weight * max(0., high - low)
            row['audited'] += m
    return unrestricted, output


def main():
    x, y, _ = sample(np.random.default_rng(20270118), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    results = {}
    for seed in (20270125, 20270126):
        rng = np.random.default_rng(seed)
        cohort = {}
        for pattern, retention in RETENTION.items():
            trials = [evaluate(model, rng, scenario, retention) for scenario in SCENARIOS for _ in range(REPEATS)]
            base = float(np.mean([width for width, _ in trials]))
            summary = {}
            for budget in BUDGETS:
                rows = [values[str(budget)] for _, values in trials]
                width = float(np.mean([row['width'] for row in rows]))
                summary[str(budget)] = {'simultaneous_coverage': float(np.mean([row['coverage'] for row in rows])),
                                        'mean_width': width, 'relative_width_reduction': 1 - width / base,
                                        'mean_audited_labels': float(np.mean([row['audited'] for row in rows]))}
            primary = summary['0.2']
            cohort[pattern] = {'unrestricted_width': base, 'methods': summary,
                               'criterion_met': bool(primary['simultaneous_coverage'] >= .95 and primary['relative_width_reduction'] >= .2)}
            print(seed, pattern, cohort[pattern], flush=True)
        results[str(seed)] = cohort
    success = all(row['criterion_met'] for cohort in results.values() for row in cohort.values())
    save_report({'design': __doc__, 'results': results, 'criterion_met': bool(success),
                 'scope': 'Artificial complete labels sampled uniformly within known bins. Simultaneous coverage concerns finite-sample observed class fractions, not market forecasts or future outcome probabilities.'},
                Path('.local/synthetic-random-label-audit.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
