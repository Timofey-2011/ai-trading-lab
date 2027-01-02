"""Independent artificial confirmation of the frozen random-label audit.

New non-Gaussian generator, nonlinear and rare target mechanisms, correlated
latent states and different missingness patterns. Two independent cohorts,
60 sequences per mechanism/pattern, 1024 observations each. Reuse the unchanged
5/10/20% audit and five-bin hypergeometric bounds. Primary 20% criterion remains
simultaneous empirical coverage >=.95 and relative width reduction >=.20 on
each retention pattern in each cohort, pooling the three mechanisms.
No financial data or historical market evaluation.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.signal import lfilter

from scripts.audit_synthetic_random_label_audit import BUDGETS, audit_labels
from scripts.evaluate_walk_forward import save_report


COUNT = 1024
REPEATS = 60
MECHANISMS = ('nonlinear', 'rare', 'mixture')
PATTERNS = ('random_sparse', 'dependent', 'block_outage')


def population(rng, mechanism, pattern):
    innovation = rng.standard_t(5, size=COUNT) * np.sqrt(3 / 5)
    state = lfilter([np.sqrt(1 - .9**2)], [1., -.9], innovation)
    probability = expit(.9 * state - (.8 if mechanism == 'rare' else 0.))
    if mechanism == 'nonlinear':
        true_probability = expit(1.2 * np.sin(state) - .4 + .25 * state**2)
    elif mechanism == 'rare':
        true_probability = expit(.8 * state - 2.8)
    else:
        regimes = np.repeat(rng.choice((-1., 1.), size=16), 64)
        true_probability = expit(regimes * state - .6)
    y = rng.random(COUNT) < true_probability
    if pattern == 'random_sparse':
        available = rng.random(COUNT) < .15
    elif pattern == 'dependent':
        available = rng.random(COUNT) < np.where(y, .9, .06) * (.5 + .5 * probability)
    else:
        active = np.repeat(rng.random(16) < .5, 64)
        available = active & (rng.random(COUNT) < np.where(y, .9, .25))
    return y, probability, available


def main():
    results = {}
    for seed in (20270127, 20270128):
        rng = np.random.default_rng(seed)
        cohort = {}
        for pattern in PATTERNS:
            trials = [audit_labels(rng, *population(rng, mechanism, pattern)) for mechanism in MECHANISMS for _ in range(REPEATS)]
            baseline = float(np.mean([width for width, _ in trials]))
            summary = {}
            for budget in BUDGETS:
                rows = [values[str(budget)] for _, values in trials]
                width = float(np.mean([row['width'] for row in rows]))
                summary[str(budget)] = {'simultaneous_coverage': float(np.mean([row['coverage'] for row in rows])),
                                        'mean_width': width, 'relative_width_reduction': 1 - width / baseline}
            primary = summary['0.2']
            cohort[pattern] = {'unrestricted_width': baseline, 'methods': summary,
                               'criterion_met': bool(primary['simultaneous_coverage'] >= .95 and primary['relative_width_reduction'] >= .2)}
            print(seed, pattern, cohort[pattern], flush=True)
        results[str(seed)] = cohort
    success = all(row['criterion_met'] for cohort in results.values() for row in cohort.values())
    save_report({'design': __doc__, 'results': results, 'criterion_met': bool(success),
                 'scope': 'Independent artificial generator and seeds, exact random sampling from finite populations within observed probability bins. Coverage concerns known complete empirical frequencies, not future probabilities.'},
                Path('.local/synthetic-random-label-audit-confirmation.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
