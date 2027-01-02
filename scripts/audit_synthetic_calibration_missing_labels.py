"""Educational robustness of probability calibration to incomplete labels.

Fixed independent artificial cohorts, 60 trajectories per condition, three
mechanisms and three availability patterns. Compare frozen and delayed full
recalibration with a predetermined conservative mixture using weight n/(n+128).
Only labels arriving strictly before each final-eight-block assessment are
used from the preceding six blocks. Primary criterion: conservative Brier gain
>=.005 with positive paired 95% lower bound under random sparsity and variable
delay for gradual and measurement shift in both cohorts, stable loss <.005.
Outcome-dependent missingness is an additional stress test. No financial data.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_delayed_calibration import metrics
from scripts.audit_synthetic_temporal_diagnostics import BLOCKS, BLOCK_SIZE, sample
from scripts.evaluate_walk_forward import save_report


REPEATS = 60
PATTERNS = ('sparse', 'variable_delay', 'selective')
SCENARIOS = ('stable', 'gradual', 'measurement')


def availability(rng, labels, pattern):
    n = len(labels)
    origin = np.arange(n) // BLOCK_SIZE
    if pattern == 'variable_delay':
        delay = rng.integers(1, 9, n)
        retained = rng.random(n) < .7
    elif pattern == 'selective':
        delay = np.full(n, 2)
        retained = rng.random(n) < np.where(labels, .8, .2)
    else:
        delay = np.full(n, 2)
        retained = rng.random(n) < .2
    return origin, origin + delay, retained


def evaluate(model, rng, scenario, pattern):
    observed, labels, _ = sample(rng, scenario)
    score = model.decision_function(observed.reshape(-1, 1))
    origin, arrival, retained = availability(rng, labels, pattern)
    frozen = expit(score)
    full, conservative = frozen.copy(), frozen.copy()
    sizes = []
    for block in range(BLOCKS - 8, BLOCKS):
        usable = retained & (origin >= block - 8) & (origin < block - 2) & (arrival < block)
        n = int(usable.sum())
        sizes.append(n)
        if n < 20 or np.unique(labels[usable]).size < 2:
            continue
        interval = slice(block * BLOCK_SIZE, (block + 1) * BLOCK_SIZE)
        calibration = LogisticRegression(max_iter=100).fit(score[usable, None], labels[usable])
        full[interval] = calibration.predict_proba(score[interval, None])[:, 1]
        weight = n / (n + 128.)
        conservative[interval] = weight * full[interval] + (1 - weight) * frozen[interval]
    tail = slice(-8 * BLOCK_SIZE, None)
    return {name: metrics(labels[tail], values[tail]) for name, values in (('frozen', frozen), ('full', full), ('conservative', conservative))}, float(np.mean(sizes))


def main():
    x, y, _ = sample(np.random.default_rng(20270118), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    output = {}
    for seed in (20270121, 20270122):
        rng = np.random.default_rng(seed)
        cohort = {}
        for pattern in PATTERNS:
            cohort[pattern] = {}
            for scenario in SCENARIOS:
                trials = [evaluate(model, rng, scenario, pattern) for _ in range(REPEATS)]
                rows = [row for row, _ in trials]
                means = {name: {metric: float(np.mean([row[name][metric] for row in rows])) for metric in rows[0][name]} for name in rows[0]}
                gain = np.asarray([row['frozen']['brier'] - row['conservative']['brier'] for row in rows])
                interval = np.quantile(gain[rng.integers(len(gain), size=(4999, len(gain)))].mean(axis=1), [.025, .975]).tolist()
                cohort[pattern][scenario] = {'metrics': means, 'mean_available_labels': float(np.mean([size for _, size in trials])),
                                             'conservative_gain': float(gain.mean()), 'paired_interval_95': interval,
                                             'criterion_met': bool(gain.mean() >= .005 and interval[0] > 0)}
                print(seed, pattern, scenario, {name: round(values['brier'], 5) for name, values in means.items()}, interval, flush=True)
        output[str(seed)] = cohort
    success = all(cohort[pattern]['gradual']['criterion_met'] and cohort[pattern]['measurement']['criterion_met'] and cohort[pattern]['stable']['conservative_gain'] > -.005 for cohort in output.values() for pattern in ('sparse', 'variable_delay'))
    save_report({'design': __doc__, 'results': output, 'criterion_met': bool(success), 'repeats_per_condition': REPEATS,
                 'scope': 'Artificial classification with delayed and missing labels. Outcome-dependent retention tests selection bias. Complete labels are used only for evaluation. No real market inference.'},
                Path('.local/synthetic-calibration-missing-labels.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
