"""Independent artificial confirmation of the frozen calibration experiment.

Keep the baseline model, six-block calibration history, two-block label delay,
evaluation window, and original Brier criteria unchanged. Test two new cohorts
of 60 sequences per mechanism with t innovations, stronger serial dependence,
different gradual/measurement degradation, and additional alternating regimes.
No market data, price outcomes, or execution decisions.
"""

from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_delayed_calibration import evaluate, REPEATS
from scripts.audit_synthetic_temporal_diagnostics import BASE_EFFECT, BLOCKS, BLOCK_SIZE, sample
from scripts.evaluate_walk_forward import save_report


SCENARIOS = ('stable', 'null', 'gradual', 'abrupt', 'measurement', 'alternating')


def new_sample(rng, scenario):
    n = BLOCKS * BLOCK_SIZE
    innovation = rng.standard_t(5, size=n) * np.sqrt(3 / 5)
    state = lfilter([np.sqrt(1 - .9**2)], [1., -.9], innovation)
    effect = np.full(BLOCKS, BASE_EFFECT)
    reliability = np.ones(BLOCKS)
    missing_rate = np.zeros(BLOCKS)
    if scenario == 'null':
        effect[:] = 0.
    elif scenario == 'gradual':
        effect[8:] = np.linspace(BASE_EFFECT, .2, BLOCKS - 8)
    elif scenario == 'abrupt':
        effect[12:] = 0.
    elif scenario == 'measurement':
        reliability[12:] = .5
        missing_rate[12:] = .15
    elif scenario == 'alternating':
        effect[12:] *= np.tile([1., -1.], (BLOCKS - 12) // 2)
    label = rng.random(n) < expit(np.repeat(effect, BLOCK_SIZE) * state)
    rel = np.repeat(reliability, BLOCK_SIZE)
    observed = rel * state + np.sqrt(1 - rel**2) * rng.standard_t(5, size=n) * np.sqrt(3 / 5)
    missing = rng.random(n) < np.repeat(missing_rate, BLOCK_SIZE)
    return np.where(missing, 0., observed), label, missing


def main():
    x, y, _ = sample(np.random.default_rng(20270118), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    output = {}
    for seed in (20270130, 20270131):
        rng = np.random.default_rng(seed)
        cohort = {}
        for scenario in SCENARIOS:
            rows = [evaluate(model, new_sample(rng, scenario)) for _ in range(REPEATS)]
            means = {name: {metric: float(np.mean([row[name][metric] for row in rows])) for metric in rows[0][name]} for name in rows[0]}
            gains = np.asarray([row['frozen']['brier'] - row['full']['brier'] for row in rows])
            interval = np.quantile(gains[rng.integers(len(gains), size=(4999, len(gains)))].mean(axis=1), [.025, .975]).tolist()
            cohort[scenario] = {'metrics': means, 'full_brier_gain': float(gains.mean()), 'paired_bootstrap_interval_95': interval,
                                'improvement_criterion': bool(gains.mean() >= .005 and interval[0] > 0)}
            print(seed, scenario, {name: round(values['brier'], 5) for name, values in means.items()}, interval, flush=True)
        output[str(seed)] = cohort
    success = all(cohort['gradual']['improvement_criterion'] and cohort['measurement']['improvement_criterion'] and cohort['stable']['full_brier_gain'] > -.005 for cohort in output.values())
    save_report({'design': __doc__, 'results': output, 'criterion_met': bool(success), 'replications_per_scenario': REPEATS,
                 'scope': 'Independent artificial generator and seeds, fixed previous calibration method. Alternating regime is a new stress control. No historical or market inference.'},
                Path('.local/synthetic-delayed-calibration-confirmation.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
