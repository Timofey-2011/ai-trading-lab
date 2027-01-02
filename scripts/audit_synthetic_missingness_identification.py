"""Educational bounds on calibration with selectively missing artificial labels.

Fixed protocol: five probability bins, two independent groups of 60 sequences
per combination of three artificial mechanisms and three retention patterns.
Inspect all final eight blocks. Missing labels cannot identify prevalence;
calculate exact finite-sample worst-case bounds and sensitivity bounds under
a stated bound R on the realized positive/negative retention-rate ratio.
Primary criterion: R=8 achieves >=95% observation-weighted coverage and >=20%
relative width reduction versus unrestricted bounds for random and 4x biased
retention in both groups. R=2/4 and 19x bias are stress controls. No finance data.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_temporal_diagnostics import BLOCK_SIZE, sample
from scripts.evaluate_walk_forward import save_report


REPEATS = 60
RATIOS = (2, 4, 8)
SCENARIOS = ('stable', 'gradual', 'measurement')
RETENTION = {'random': (.2, .2), 'biased_4x': (.8, .2), 'biased_19x': (.95, .05)}


def bound(count, positive, negative, ratio):
    # Given total count, each proposed total positive count implies realized
    # observed positive and negative retention rates. Cross multiplication
    # handles zero observed class counts without a division by zero.
    options = np.arange(positive, count - negative + 1)
    if ratio is not None:
        left = positive * (count - options)
        right = negative * options
        options = options[(left <= ratio * right) & (right <= ratio * left)]
    if not len(options):
        return None
    return float(options[0] / count), float(options[-1] / count)


def evaluate(model, rng, scenario, retention):
    observed, labels, _ = sample(rng, scenario)
    tail = slice(-8 * BLOCK_SIZE, None)
    y = labels[tail]
    probabilities = expit(model.decision_function(observed[tail, None]))
    retained = rng.random(len(y)) < np.where(y, retention[0], retention[1])
    bins = np.minimum((probabilities * 5).astype(int), 4)
    output = {str(r): {'coverage': 0., 'width': 0., 'infeasible': 0.} for r in (None, *RATIOS)}
    for k in range(5):
        selected = bins == k
        count = int(selected.sum())
        if not count:
            continue
        positive = int((selected & retained & y).sum())
        negative = int((selected & retained & ~y).sum())
        actual = float(y[selected].mean())
        weight = count / len(y)
        for ratio in (None, *RATIOS):
            values = output[str(ratio)]
            interval = bound(count, positive, negative, ratio)
            if interval is None:
                values['infeasible'] += weight
                interval = bound(count, positive, negative, None)
            values['coverage'] += weight * (interval[0] - 1e-12 <= actual <= interval[1] + 1e-12)
            values['width'] += weight * (interval[1] - interval[0])
    return output


def main():
    x, y, _ = sample(np.random.default_rng(20270118), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    results = {}
    for seed in (20270123, 20270124):
        rng = np.random.default_rng(seed)
        cohort = {}
        for pattern, retention in RETENTION.items():
            cohort[pattern] = {}
            for scenario in SCENARIOS:
                trials = [evaluate(model, rng, scenario, retention) for _ in range(REPEATS)]
                summary = {ratio: {key: float(np.mean([row[ratio][key] for row in trials])) for key in metrics} for ratio, metrics in trials[0].items()}
                width_reduction = 1 - summary['8']['width'] / summary['None']['width']
                cohort[pattern][scenario] = {'methods': summary, 'width_reduction_R8': width_reduction,
                                             'criterion_met': bool(summary['8']['coverage'] >= .95 and width_reduction >= .2)}
                print(seed, pattern, scenario, cohort[pattern][scenario], flush=True)
        results[str(seed)] = cohort
    success = all(cohort[pattern][scenario]['criterion_met'] for cohort in results.values() for pattern in ('random', 'biased_4x') for scenario in SCENARIOS)
    save_report({'design': __doc__, 'results': results, 'criterion_met': bool(success), 'replications_per_condition': REPEATS,
                 'scope': 'Artificial counts. Coverage refers to empirical full-label bin means, not predictive confidence. Bounds assume realized retention-rate ratios, not merely generating probabilities; infeasible narrow bounds revert to unrestricted bounds. No historical or market inference.'},
                Path('.local/synthetic-missingness-identification.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
