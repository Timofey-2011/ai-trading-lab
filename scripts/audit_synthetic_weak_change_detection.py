"""Compare educational sequential diagnostics at a common false-alarm budget.

Fixed four-block loss monitor versus cumulative loss and calibration-residual
monitors. Training, reference centering, threshold calibration, and two test
cohorts use independent artificial random streams. Labels arrive two blocks
late; the first available alarm ends each monitoring episode. No finance data.
"""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_diagnostic_resolution import CHANGE, LABEL_DELAY, scenario
from scripts.audit_synthetic_temporal_diagnostics import BLOCKS, BLOCK_SIZE, WINDOW, sample
from scripts.evaluate_walk_forward import save_report


METHODS = ('rolling_brier', 'cumulative_brier', 'rolling_residual', 'cumulative_residual')
CALIBRATION = 600
REPEATS = 300
CASES = [('stable', 0.)] + [(mode, magnitude) for mode in ('conditional', 'measurement') for magnitude in (.05, .1, .25)]


def block_scores(model, observed, labels):
    probability = model.predict_proba(observed.reshape(-1, 1))[:, 1]
    loss = (probability - labels)**2
    residual = (probability - labels) * observed
    return {'brier': loss.reshape(-1, BLOCK_SIZE).mean(axis=1),
            'residual': residual.reshape(-1, BLOCK_SIZE).mean(axis=1)}


def monitors(model, data, reference):
    observed, labels, _ = data
    features = block_scores(model, observed, labels)
    output = {}
    for name, blocks in features.items():
        z = (blocks - reference[name][0]) / reference[name][1]
        z = z[:BLOCKS - LABEL_DELAY]
        output['rolling_' + name] = np.convolve(z, np.ones(WINDOW) / WINDOW, mode='valid')
        running = 0.
        cumulative = []
        for value in z:
            running = max(0., running + value - .1)
            cumulative.append(running)
        output['cumulative_' + name] = np.asarray(cumulative)
    return output


def main():
    x, y, _ = sample(np.random.default_rng(20270101), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    x, y, _ = sample(np.random.default_rng(20270106), 'stable', blocks=512)
    reference = {name: (float(values.mean()), float(values.std(ddof=1))) for name, values in block_scores(model, x, y).items()}
    calibration_rng = np.random.default_rng(20270107)
    calibration = [monitors(model, scenario(calibration_rng, 'stable', 0.), reference) for _ in range(CALIBRATION)]
    thresholds = {name: float(np.quantile([row[name].max() for row in calibration], .95, method='higher')) for name in METHODS}
    output = {}
    for seed in (20270108, 20270109):
        rng = np.random.default_rng(seed)
        cohort = {}
        for mode, magnitude in CASES:
            rows = [monitors(model, scenario(rng, mode, magnitude), reference) for _ in range(REPEATS)]
            results = {}
            for name in METHODS:
                offset = LABEL_DELAY + (WINDOW - 1 if name.startswith('rolling') else 0)
                first = [next((index + offset for index in np.flatnonzero(row[name] > thresholds[name])), None) for row in rows]
                delays = [value - CHANGE for value in first if value is not None and value >= CHANGE]
                results[name] = {'any_alarm_rate': sum(value is not None for value in first) / REPEATS,
                                 'early_alarm_rate': sum(value is not None and value < CHANGE for value in first) / REPEATS,
                                 'post_change_first_alarm_rate': len(delays) / REPEATS,
                                 'median_delay_among_detected': float(np.median(delays)) if delays else None}
            cohort[f'{mode}_{magnitude}'] = results
        output[str(seed)] = cohort
    save_report({'design': __doc__, 'thresholds': thresholds, 'results': output,
                 'repeats_per_case_per_cohort': REPEATS, 'calibration_repeats': CALIBRATION,
                 'scope': 'Artificial classification diagnostics with fixed sequence-wide thresholds. Residual monitoring is sensitive to the specifically constructed mechanism; performance is not transferable evidence for market prediction.'}, Path('.local/synthetic-weak-change-detection.json'))
    for seed, cohort in output.items():
        print(seed)
        for case, values in cohort.items():
            print(case, {name: round(row['any_alarm_rate'] if case == 'stable_0.0' else row['post_change_first_alarm_rate'], 3) for name, row in values.items()})


if __name__ == '__main__':
    main()
