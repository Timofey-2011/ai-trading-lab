"""Independent educational stress test of calibration when conditions switch.

Fixed baseline and delayed calibration remain unchanged. Two new cohorts of
60 sequences for stable and alternating latent effects with dwell times of
1, 2, 4 and 8 blocks. Heavy-tailed innovations and serial dependence. Compare
with the uninformative probability 0.5. Primary criterion: full calibration
beats 0.5 by >=0.005 Brier with positive lower 95% trajectory-bootstrap bounds
for both one- and two-block dwell times in both cohorts. No financial inputs.
"""

from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_delayed_calibration import evaluate, REPEATS
from scripts.audit_synthetic_temporal_diagnostics import BASE_EFFECT, BLOCKS, BLOCK_SIZE, sample
from scripts.evaluate_walk_forward import save_report


DWELLS = (1, 2, 4, 8)


def switching_sample(rng, dwell):
    n = BLOCKS * BLOCK_SIZE
    innovation = rng.standard_t(5, size=n) * np.sqrt(3 / 5)
    state = lfilter([np.sqrt(1 - .9**2)], [1., -.9], innovation)
    effect = np.full(BLOCKS, BASE_EFFECT)
    if dwell:
        # Randomize the starting sign independently of the observations.
        sign = rng.choice((-1., 1.))
        effect[8:] *= sign * (-1.)**(np.arange(BLOCKS - 8) // dwell)
    labels = rng.random(n) < expit(np.repeat(effect, BLOCK_SIZE) * state)
    return state, labels, np.zeros(n, dtype=bool)


def main():
    x, y, _ = sample(np.random.default_rng(20270118), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    output = {}
    for seed in (20270201, 20270202):
        rng = np.random.default_rng(seed)
        cohort = {}
        for dwell in (0, *DWELLS):
            trials = [evaluate(model, switching_sample(rng, dwell)) for _ in range(REPEATS)]
            means = {name: {metric: float(np.mean([row[name][metric] for row in trials])) for metric in trials[0][name]} for name in trials[0]}
            gains = np.asarray([.25 - row['full']['brier'] for row in trials])
            interval = np.quantile(gains[rng.integers(len(gains), size=(4999, len(gains)))].mean(axis=1), [.025, .975]).tolist()
            cohort[str(dwell)] = {'metrics': means, 'constant_brier': .25, 'full_gain_vs_constant': float(gains.mean()),
                                  'interval_95': interval, 'criterion_met': bool(gains.mean() >= .005 and interval[0] > 0)}
            print(seed, dwell, {name: round(values['brier'], 5) for name, values in means.items()}, interval, flush=True)
        output[str(seed)] = cohort
    success = all(cohort[str(dwell)]['criterion_met'] for cohort in output.values() for dwell in (1, 2))
    save_report({'design': __doc__, 'results': output, 'criterion_met': bool(success), 'replications_per_condition': REPEATS,
                 'scope': 'Artificial classification only; outcome relationship deliberately reverses. A positive duration is the number of blocks before each reversal. No price outcomes or historical inference.'},
                Path('.local/synthetic-calibration-switching.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
