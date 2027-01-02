"""Educational probability calibration with delayed artificial labels.

Fixed comparison of frozen, intercept-only and intercept-plus-slope probability
calibration using at most six completed blocks and two-block label delay.
Independent training and two test cohorts each with 60 sequences per scenario,
24 blocks of 128 samples; evaluation on final eight blocks. Primary criterion:
full recalibration lowers mean Brier by >=.005 with positive paired 95% lower
bound for gradual and measurement degradation in both cohorts, and stable
degradation stays below .005. No historical market or financial inputs.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_temporal_diagnostics import BLOCKS, BLOCK_SIZE, SCENARIOS, sample
from scripts.evaluate_walk_forward import save_report


REPEATS = 60
DELAY = 2
HISTORY = 6


def metrics(y, p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(np.mean(bins == k) * abs(p[bins == k].mean() - y[bins == k].mean()) for k in range(10) if np.any(bins == k))
    return {'brier': float(np.mean((p-y)**2)), 'logloss': float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
            'ece10': float(ece), 'accuracy': float(np.mean((p >= .5) == y))}


def probability_sequences(model, data):
    observed, labels, _ = data
    score = model.decision_function(observed.reshape(-1, 1))
    probabilities = {'frozen': expit(score), 'intercept': expit(score), 'full': expit(score)}
    for block in range(HISTORY + DELAY, BLOCKS):
        stop = (block - DELAY) * BLOCK_SIZE
        start = stop - HISTORY * BLOCK_SIZE
        previous = labels[start:stop]
        x = score[start:stop]
        assessment = slice(block * BLOCK_SIZE, (block + 1) * BLOCK_SIZE)
        if np.unique(previous).size < 2:
            continue
        intercept = brentq(lambda value: expit(x + value).mean() - previous.mean(), -30., 30.)
        probabilities['intercept'][assessment] = expit(score[assessment] + intercept)
        calibration = LogisticRegression(max_iter=100).fit(x.reshape(-1, 1), previous)
        probabilities['full'][assessment] = calibration.predict_proba(score[assessment].reshape(-1, 1))[:, 1]
    return probabilities


def evaluate(model, data):
    labels = data[1]
    probabilities = probability_sequences(model, data)
    tail = slice(-8 * BLOCK_SIZE, None)
    return {name: metrics(labels[tail], values[tail]) for name, values in probabilities.items()}


def main():
    x, y, _ = sample(np.random.default_rng(20270118), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    output = {}
    for seed in (20270119, 20270120):
        rng = np.random.default_rng(seed)
        cohort = {}
        for scenario in SCENARIOS:
            rows = [evaluate(model, sample(rng, scenario)) for _ in range(REPEATS)]
            means = {name: {metric: float(np.mean([row[name][metric] for row in rows])) for metric in rows[0][name]} for name in rows[0]}
            gains = np.asarray([row['frozen']['brier'] - row['full']['brier'] for row in rows])
            bootstrap = gains[rng.integers(len(gains), size=(4999, len(gains)))].mean(axis=1)
            interval = np.quantile(bootstrap, [.025, .975]).tolist()
            cohort[scenario] = {'metrics': means, 'full_brier_gain': float(gains.mean()), 'paired_bootstrap_interval_95': interval,
                                'improvement_criterion': bool(gains.mean() >= .005 and interval[0] > 0)}
            print(seed, scenario, {name: round(values['brier'], 5) for name, values in means.items()}, interval, flush=True)
        output[str(seed)] = cohort
    success = all(cohort['gradual']['improvement_criterion'] and cohort['measurement']['improvement_criterion'] and cohort['stable']['full_brier_gain'] > -.005 for cohort in output.values())
    save_report({'design': __doc__, 'results': output, 'criterion_met': bool(success), 'repeats_per_scenario': REPEATS,
                 'scope': 'Artificial classification sequences with known label availability; calibration measures computed only for final evaluation blocks; no real market inference.'},
                Path('.local/synthetic-delayed-calibration.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
