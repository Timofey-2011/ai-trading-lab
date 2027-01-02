"""Educational experiment: detect degradation in artificial sequential classification.

A frozen classifier observes a simulated correlated sensor, with binary labels
generated from a latent Gaussian process. The evaluation scenarios vary the
known label mechanism or sensor measurement. Thresholds for two diagnostic
statistics are calibrated using only independent stable simulations, with the
maximum over all rolling windows controlling sequence-wide false alarms.
No market inputs, price labels, individual predictions or portfolio decisions.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.evaluate_walk_forward import save_report


BLOCKS = 24
BLOCK_SIZE = 128
WINDOW = 4
BASE_EFFECT = 1.8
CALIBRATION_REPEATS = 400
TEST_REPEATS = 200
SCENARIOS = ('stable', 'null', 'gradual', 'abrupt', 'measurement')


def sample(rng, scenario, blocks=BLOCKS):
    n = blocks * BLOCK_SIZE
    innovation = rng.normal(size=n)
    state = np.empty(n)
    state[0] = innovation[0]
    for index in range(1, n):
        state[index] = .65 * state[index - 1] + np.sqrt(1 - .65**2) * innovation[index]
    effect = np.full(blocks, BASE_EFFECT)
    reliability = np.ones(blocks)
    missing_rate = np.zeros(blocks)
    if scenario == 'null':
        effect[:] = 0
    elif scenario == 'gradual':
        effect[8:] = np.linspace(BASE_EFFECT, 0, blocks - 8)
    elif scenario == 'abrupt':
        effect[12:] = 0
    elif scenario == 'measurement':
        reliability[12:] = .35
        missing_rate[12:] = .25
    label = rng.random(n) < expit(np.repeat(effect, BLOCK_SIZE) * state)
    rel = np.repeat(reliability, BLOCK_SIZE)
    observed = rel * state + np.sqrt(1 - rel**2) * rng.normal(size=n)
    missing = rng.random(n) < np.repeat(missing_rate, BLOCK_SIZE)
    return np.where(missing, 0, observed), label, missing


def diagnostics(model, data):
    observed, labels, missing = data
    probability = model.predict_proba(observed.reshape(-1, 1))[:, 1]
    errors = (probability - labels)**2
    x = observed.reshape(BLOCKS, BLOCK_SIZE)
    input_score = np.abs(x.mean(axis=1)) + np.abs(x.std(axis=1) - 1) + missing.reshape(BLOCKS, BLOCK_SIZE).mean(axis=1)
    supervised_score = errors.reshape(BLOCKS, BLOCK_SIZE).mean(axis=1)
    rolling = lambda values: np.convolve(values, np.ones(WINDOW) / WINDOW, mode='valid')
    tail = slice(-8 * BLOCK_SIZE, None)
    return {'input': rolling(input_score), 'supervised': rolling(supervised_score),
            'accuracy': float(np.mean((probability[tail] >= .5) == labels[tail])),
            'brier': float(errors[tail].mean())}


def main():
    training_rng = np.random.default_rng(20270101)
    x, y, _ = sample(training_rng, 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    calibration_rng = np.random.default_rng(20270102)
    calibration = [diagnostics(model, sample(calibration_rng, 'stable')) for _ in range(CALIBRATION_REPEATS)]
    thresholds = {name: float(np.quantile([row[name].max() for row in calibration], .95, method='higher'))
                  for name in ('input', 'supervised')}
    evaluation_rng = np.random.default_rng(20270103)
    result = {}
    for scenario in SCENARIOS:
        rows = [diagnostics(model, sample(evaluation_rng, scenario)) for _ in range(TEST_REPEATS)]
        summary = {metric: float(np.mean([row[metric] for row in rows])) for metric in ('accuracy', 'brier')}
        # A rolling window is available only at its final block.
        change = {'stable': 0, 'null': 0, 'gradual': 8, 'abrupt': 12, 'measurement': 12}[scenario]
        for name, threshold in thresholds.items():
            alarm_times = [np.flatnonzero(row[name] > threshold) + WINDOW - 1 for row in rows]
            summary[name + '_any_alarm_rate'] = float(np.mean([len(times) > 0 for times in alarm_times]))
            summary[name + '_post_change_alarm_rate'] = float(np.mean([np.any(times >= change) for times in alarm_times]))
            if change:
                summary[name + '_premature_alarm_rate'] = float(np.mean([np.any(times < change) for times in alarm_times]))
        result[scenario] = summary
    report = {'design': __doc__, 'thresholds': thresholds, 'results': result,
              'blocks': BLOCKS, 'observations_per_block': BLOCK_SIZE, 'calibration_repeats': CALIBRATION_REPEATS,
              'evaluation_repeats_per_scenario': TEST_REPEATS,
              'scope': 'Artificial classification only; conditional shift may be invisible to input-only diagnostics by design. Simulated alarm performance does not establish market predictability.'}
    save_report(report, Path('.local/synthetic-temporal-diagnostics.json'))
    print('thresholds', thresholds)
    for scenario, row in result.items():
        print(scenario, row)


if __name__ == '__main__':
    main()
