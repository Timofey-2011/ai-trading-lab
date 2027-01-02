"""Educational diagnostics for outdated calibration on artificial sequences.

Frozen six-block calibration and two-block label delay. Compare a recent/older
association contrast and dispersion of completed-block associations. Thresholds
are independently calibrated at the 95th percentile of stable block scores.
Two evaluation cohorts, 60 trajectories per condition, irregular hidden regime
changes with hazards 0.1/0.3 and stable control. Target: full calibration Brier
> 0.25 on the current block, observed only afterward. Primary criterion for
contrast: >=70% sensitivity and <=10% false-positive rate in both change
conditions and both cohorts. No historical or financial inputs.
"""

from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scripts.audit_synthetic_delayed_calibration import DELAY, HISTORY, REPEATS, probability_sequences
from scripts.audit_synthetic_temporal_diagnostics import BASE_EFFECT, BLOCKS, BLOCK_SIZE, sample
from scripts.evaluate_walk_forward import save_report


HAZARDS = (0., .1, .3)


def irregular_sample(rng, hazard):
    n = BLOCKS * BLOCK_SIZE
    innovation = rng.standard_t(5, size=n) * np.sqrt(3 / 5)
    state = lfilter([np.sqrt(1 - .9**2)], [1., -.9], innovation)
    switches = rng.random(BLOCKS - 8) < hazard
    effect = np.full(BLOCKS, BASE_EFFECT)
    effect[8:] *= (-1.)**np.cumsum(switches)
    labels = rng.random(n) < expit(np.repeat(effect, BLOCK_SIZE) * state)
    return state, labels, np.zeros(n, dtype=bool)


def scores(model, data):
    observed, labels, _ = data
    score = model.decision_function(observed.reshape(-1, 1))
    association = ((2 * labels.astype(float) - 1) * score).reshape(BLOCKS, BLOCK_SIZE).mean(axis=1)
    full = probability_sequences(model, data)['full']
    current_loss = ((full - labels)**2).reshape(BLOCKS, BLOCK_SIZE).mean(axis=1)
    diagnostics = {'contrast': [], 'dispersion': [], 'harmful': []}
    for block in range(BLOCKS - 8, BLOCKS):
        stop = block - DELAY
        history = association[stop - HISTORY:stop]
        diagnostics['contrast'].append(abs(history[-2:].mean() - history[:-2].mean()))
        diagnostics['dispersion'].append(history.std(ddof=1))
        diagnostics['harmful'].append(current_loss[block] > .25)
    return {key: np.asarray(value) for key, value in diagnostics.items()}


def rates(rows, name, threshold):
    truth = np.concatenate([row['harmful'] for row in rows])
    alarms = np.concatenate([row[name] > threshold for row in rows])
    positive = int(truth.sum())
    negative = int((~truth).sum())
    counts = np.asarray([[np.sum((row[name] > threshold) & row['harmful']), np.sum(row['harmful']),
                          np.sum((row[name] > threshold) & ~row['harmful']), np.sum(~row['harmful'])] for row in rows])
    rng = np.random.default_rng(20270206)
    boot = counts[rng.integers(len(counts), size=(4999, len(counts)))].sum(axis=1)
    sensitivity_draws = boot[boot[:, 1] > 0, 0] / boot[boot[:, 1] > 0, 1]
    false_draws = boot[boot[:, 3] > 0, 2] / boot[boot[:, 3] > 0, 3]
    return {'sensitivity': float(np.sum(alarms & truth) / positive) if positive else None,
            'false_positive_rate': float(np.sum(alarms & ~truth) / negative) if negative else None,
            'sensitivity_interval_95': np.quantile(sensitivity_draws, [.025, .975]).tolist() if len(sensitivity_draws) else None,
            'false_positive_interval_95': np.quantile(false_draws, [.025, .975]).tolist() if len(false_draws) else None,
            'harmful_blocks': positive, 'other_blocks': negative, 'alarms': int(alarms.sum())}


def main():
    x, y, _ = sample(np.random.default_rng(20270118), 'stable', blocks=96)
    model = LogisticRegression().fit(x.reshape(-1, 1), y)
    calibration_rng = np.random.default_rng(20270203)
    calibration = [scores(model, irregular_sample(calibration_rng, 0.)) for _ in range(120)]
    thresholds = {name: float(np.quantile(np.concatenate([row[name] for row in calibration]), .95, method='higher')) for name in ('contrast', 'dispersion')}
    results = {}
    for seed in (20270204, 20270205):
        rng = np.random.default_rng(seed)
        cohort = {}
        for hazard in HAZARDS:
            rows = [scores(model, irregular_sample(rng, hazard)) for _ in range(REPEATS)]
            summary = {name: rates(rows, name, threshold) for name, threshold in thresholds.items()}
            primary = summary['contrast']
            summary['criterion_met'] = bool(primary['sensitivity'] is not None and primary['false_positive_rate'] is not None and primary['sensitivity'] >= .7 and primary['false_positive_rate'] <= .1)
            cohort[str(hazard)] = summary
            print(seed, hazard, summary, flush=True)
        results[str(seed)] = cohort
    success = all(cohort[str(hazard)]['criterion_met'] for cohort in results.values() for hazard in (.1, .3))
    save_report({'design': __doc__, 'thresholds': thresholds, 'results': results, 'criterion_met': bool(success),
                 'scope': 'Artificial classification only. Block scores use delayed completed labels; current outcome labels are evaluation only. Blocks within trajectories are dependent. Reported rates are descriptive, not market predictions.'},
                Path('.local/synthetic-stale-calibration.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
