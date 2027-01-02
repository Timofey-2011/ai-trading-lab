"""Resolution of diagnostic alarms for weak artificial sequential changes.

Fixed independent calibration and test simulations. A second noisy sensor is
available for diagnosis only. Both sensors observe the same latent variable;
sensor degradation can preserve the marginal distribution of the first sensor.
The outcome-based statistic becomes available with a two-block label delay.
This is an educational non-financial classification experiment.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_temporal_diagnostics import BLOCKS, BLOCK_SIZE, WINDOW, BASE_EFFECT, CALIBRATION_REPEATS, TEST_REPEATS, diagnostics, sample
from scripts.evaluate_walk_forward import save_report


CHANGE = 12
LABEL_DELAY = 2
LEVELS = (.1, .25, .5)


def scenario(rng, mode, magnitude):
    n = BLOCKS * BLOCK_SIZE
    innovation = rng.normal(size=n)
    state = np.empty(n)
    state[0] = innovation[0]
    for index in range(1, n):
        state[index] = .65 * state[index - 1] + np.sqrt(1 - .65**2) * innovation[index]
    effect = np.full(n, BASE_EFFECT)
    reliability = np.ones(n)
    if mode == 'conditional':
        effect[CHANGE * BLOCK_SIZE:] *= 1 - magnitude
    elif mode == 'measurement':
        reliability[CHANGE * BLOCK_SIZE:] -= magnitude
    elif mode != 'stable':
        raise ValueError(mode)
    observed = reliability * state + np.sqrt(1 - reliability**2) * rng.normal(size=n)
    second = .8 * state + .6 * rng.normal(size=n)
    label = rng.random(n) < expit(effect * state)
    return observed, label, second


def scores(model, data):
    observed, labels, second = data
    ordinary = diagnostics(model, (observed, labels, np.zeros(len(labels), dtype=bool)))
    paired = [np.corrcoef(x, y)[0, 1] for x, y in zip(observed.reshape(BLOCKS, BLOCK_SIZE), second.reshape(BLOCKS, BLOCK_SIZE))]
    ordinary['sensor'] = 1 - np.convolve(paired, np.ones(WINDOW) / WINDOW, mode='valid')
    return ordinary


def first_available_alarm(values, threshold, delay):
    times = np.flatnonzero(values > threshold) + WINDOW - 1 + delay
    usable = times[(times >= CHANGE) & (times < BLOCKS)]
    return int(usable[0]) if len(usable) else None


def main():
    x, y, _ = sample(np.random.default_rng(20270101), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    names = ('input', 'supervised', 'sensor')
    calibration_rng = np.random.default_rng(20270104)
    calibration = [scores(model, scenario(calibration_rng, 'stable', 0)) for _ in range(CALIBRATION_REPEATS)]
    thresholds = {name: float(np.quantile([row[name].max() for row in calibration], .95, method='higher')) for name in names}
    evaluation_rng = np.random.default_rng(20270105)
    output = {}
    for mode, magnitude in [('stable', 0)] + [(kind, level) for kind in ('conditional', 'measurement') for level in LEVELS]:
        rows = [scores(model, scenario(evaluation_rng, mode, magnitude)) for _ in range(TEST_REPEATS)]
        alarms = {name: [first_available_alarm(row[name], thresholds[name], LABEL_DELAY if name == 'supervised' else 0) for row in rows] for name in names}
        metrics = {'accuracy': float(np.mean([row['accuracy'] for row in rows])), 'brier': float(np.mean([row['brier'] for row in rows]))}
        for name, times in alarms.items():
            hits = [value - CHANGE for value in times if value is not None]
            metrics[name + '_alarm_rate'] = len(hits) / TEST_REPEATS
            metrics[name + '_median_delay_blocks_among_detected'] = float(np.median(hits)) if hits else None
        metrics['supervised_and_sensor_alarm_rate'] = float(np.mean([a is not None and b is not None for a, b in zip(alarms['supervised'], alarms['sensor'])]))
        output[f'{mode}_{magnitude}'] = metrics
    save_report({'design': __doc__, 'thresholds': thresholds, 'results': output, 'change_block': CHANGE,
                 'label_delay_blocks': LABEL_DELAY, 'calibration_repeats': CALIBRATION_REPEATS,
                 'test_repeats_per_scenario': TEST_REPEATS,
                 'scope': 'Alarm rates count available alarms within the second half of a fixed artificial sequence. Marginal sensor distribution is preserved; no causal conclusions about historical markets.'}, Path('.local/synthetic-diagnostic-resolution.json'))
    for name, row in output.items():
        print(name, row)


if __name__ == '__main__':
    main()
