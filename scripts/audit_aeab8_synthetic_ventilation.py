"""AEAB-8 educational extension: sealed synthetic ventilation sensor benchmark.

Fixed before evaluation: independent 672-hour chambers, 40 training episodes
(seed 741101), 12 descriptive development episodes (741102), 40 held-out
(741103). Held-out ventilation dynamics differ from training. Target is the
first crossing of an artificial concentration threshold, within 1/3/6/12 hours
or later. Use AEAB-8's unchanged causal feature transform, HGB parameters,
clean/one-stress-per-row/resampled controls, identical 5 test stress conditions.
Primary endpoint: paired episode-bootstrap stress RPS reduction >5% lower
95% bound vs both controls; upper clean loss bound <2% vs both. Require all
four stress conditions improve, >=30 test episodes, >=500 test anchors and
all five classes. Secondary: five-class balanced accuracy, binary (12h)
balanced accuracy, RPS, log loss. No tuning on test. No market data or model.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from scripts.audit_nonfinancial_sensor_robustness import (
    SCENARIOS, SEED, collect_site, fit, rps_rows, transform,
)
from scripts.audit_nonfinancial_transition_distribution import probability_scores
from scripts.evaluate_walk_forward import save_report

METHODS = ('ordinary', 'robust', 'resampled')
HOURS = 672
TRAIN_SEED, DEV_SEED, TEST_SEED = 741101, 741102, 741103


def episodes(seed, count, shifted, offset, *, return_state=False, return_previous=False, persistence_range=None, sensor_noise=None):
    rng = np.random.default_rng(seed)
    persistence_range = persistence_range or ((.72, .91) if shifted else (.60, .85))
    sensor_noise = (.22 if shifted else .12) if sensor_noise is None else sensor_noise
    rows = []
    states = []
    previous_states = []
    for episode in range(count):
        weather = rng.normal(size=(HOURS, 3))
        activity = rng.normal(size=HOURS)
        state = np.zeros(HOURS)
        persistence = rng.uniform(*persistence_range)
        for hour in range(1, HOURS):
            cycle = np.sin(2 * np.pi * hour / 24 + episode)
            state[hour] = persistence * state[hour - 1] + .55 * activity[hour] + .20 * weather[hour, 0] + .36 * cycle
        sensors = np.column_stack((state, activity, state + weather[:, 1], activity - weather[:, 0], weather))
        sensors += rng.normal(0, sensor_noise, sensors.shape)
        dates = (offset + episode * HOURS + np.arange(HOURS)) * 3600
        start = int(dates[0]); end = int(dates[-1]) + 3600
        samples = collect_site(dates, state, sensors, 0, 1, 0., train_end=start, test_start=end, local_offset_hours=0)
        rows.extend((episode, target, base, past) for _, target, base, past in samples)
        if return_state:
            states.extend((state[(timestamp - start) // 3600], persistence,
                           (timestamp - start) // 3600, episode) for timestamp, _, _, _ in samples)
        if return_previous:
            previous_states.extend(state[(timestamp - start) // 3600 - 1] for timestamp, _, _, _ in samples)
    result = tuple(np.asarray(values) for values in zip(*rows))
    if return_previous:
        if not return_state:
            raise ValueError("Previous state requires oracle metadata")
        return result, np.asarray(states), np.asarray(previous_states)
    return (result, np.asarray(states)) if return_state else result


def scores(y, probability):
    return {**probability_scores(y, probability),
            'balanced_accuracy_5': float(balanced_accuracy_score(y, probability.argmax(axis=1))),
            'balanced_accuracy_12h': float(balanced_accuracy_score(y < 4, probability[:, :4].sum(axis=1) >= .5))}


def interval(groups, control, robust):
    keys = np.unique(groups)
    a = np.array([control[groups == key].mean() for key in keys])
    b = np.array([robust[groups == key].mean() for key in keys])
    indices = np.random.default_rng(741104).integers(len(keys), size=(9999, len(keys)))
    gain = 1 - b[indices].mean(axis=1) / a[indices].mean(axis=1)
    return {'relative_gain': float(1 - b.mean() / a.mean()), 'interval_95': np.quantile(gain, [.025, .975]).tolist(), 'groups': len(keys)}


def run():
    train = episodes(TRAIN_SEED, 40, False, 0)
    development = episodes(DEV_SEED, 12, False, 40 * HOURS)
    test = episodes(TEST_SEED, 40, True, 52 * HOURS)
    _, y_train, base, cube = train
    scale = np.quantile(cube, .75, axis=(0, 1)) - np.quantile(cube, .25, axis=(0, 1))
    training = {scenario: transform(base, cube, scenario, scale, SEED + 1) for scenario in SCENARIOS}
    assignment = np.random.default_rng(SEED + 2).integers(len(SCENARIOS), size=len(y_train))
    augmented = training['clean'].copy()
    for index, scenario in enumerate(SCENARIOS):
        augmented[assignment == index] = training[scenario][assignment == index]
    resample = np.random.default_rng(SEED + 10).integers(len(y_train), size=len(y_train))
    with threadpool_limits(limits=2):
        models = {'ordinary': fit(training['clean'], y_train), 'robust': fit(augmented, y_train),
                  'resampled': fit(training['clean'][resample], y_train[resample])}
        _, dev_y, dev_base, dev_cube = development
        dev_x = transform(dev_base, dev_cube, 'clean', scale, SEED + 3)
        dev = {name: scores(dev_y, model.predict_proba(dev_x)) for name, model in models.items()}
        groups, y, base, cube = test
        predictions = {}
        for scenario in SCENARIOS:
            x = transform(base, cube, scenario, scale, SEED + 4)
            predictions[scenario] = {name: model.predict_proba(x) for name, model in models.items()}
    evaluation = {scenario: {name: scores(y, p) for name, p in variants.items()} for scenario, variants in predictions.items()}
    stress = {name: np.mean([rps_rows(y, predictions[s][name]) for s in SCENARIOS[1:]], axis=0) for name in METHODS}
    clean = {name: rps_rows(y, predictions['clean'][name]) for name in METHODS}
    comparisons = {name: {'stress': interval(groups, stress[name], stress['robust']),
                          'clean': interval(groups, clean[name], clean['robust'])} for name in ('ordinary', 'resampled')}
    counts = {name: {'episodes': len(np.unique(data[0])), 'anchors': len(data[1]), 'classes': np.bincount(data[1], minlength=5).tolist()}
              for name, data in [('train', train), ('development', development), ('test', test)]}
    eligible = len(np.unique(groups)) >= 30 and len(y) >= 500 and np.all(np.bincount(y, minlength=5) > 0)
    success = eligible and all(result['stress']['interval_95'][0] > .05 and result['clean']['interval_95'][0] > -.02 for result in comparisons.values())
    success = success and all(evaluation[s]['robust']['rps'] < evaluation[s][name]['rps'] for s in SCENARIOS[1:] for name in ('ordinary', 'resampled'))
    return {'design': __doc__, 'counts': counts, 'development': dev, 'evaluation': evaluation,
            'comparisons': comparisons, 'criterion_met': bool(success), 'eligible': bool(eligible)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('.local/aeab8-synthetic-ventilation.json'))
    args = parser.parse_args()
    report = run()
    save_report(report, args.output)
    print('Counts:', report['counts'])
    print('Comparison:', report['comparisons'])
    print('Criterion met:', report['criterion_met'])


if __name__ == '__main__':
    main()
