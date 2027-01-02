"""Synthetic ventilation oracle preregistration.

Use the existing exploratory held-out episodes (seed 741103) and one new
independent set (741105), 40 episodes each, unchanged generator. The oracle
knows current noiseless artificial concentration, chamber persistence and clock,
which are unavailable together to AEAB-8. It never uses realized future noise.
For each anchor, integrate the known stochastic mechanism by 8192 independent
simulated futures (fixed seed 741106; independent from generator). Five classes
are crossing within 1/3/6/12 hours or later. Compare observed accuracy, RPS,
log loss and expected balanced-accuracy Bayes ceiling conditional on oracle
information. Evaluate ordinary argmax and class-prior-adjusted Bayes decisions;
priors are conditional probability averages, never observed test labels. Report
pooled RPS difference on the old matched test (stored baseline has no row scores), and the
new set separately as replication of the ceiling. Primary criterion: expected
five-class balanced accuracy at least 40% on both sets implies substantial
headroom relative to prior observed 27.76%; otherwise unknown future noise is a
major limitation even with privileged state. This is a nonfinancial simulation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from scripts.audit_aeab8_synthetic_ventilation import HOURS, TEST_SEED, episodes, scores
from scripts.evaluate_walk_forward import save_report

DRAWS = 8192
ORACLE_SEED = 741106
BASELINE = Path('.local/aeab8-synthetic-ventilation.json')


def probabilities(metadata, seed):
    rng = np.random.default_rng(seed)
    results = []
    # Chunk independent anchors to limit CPU memory.
    for first in range(0, len(metadata), 64):
        rows = metadata[first:first + 64]
        state = np.broadcast_to(rows[:, 0, None], (len(rows), DRAWS)).copy()
        crossing = np.full(state.shape, 13, dtype=np.int8)
        for ahead in range(1, 13):
            cycle = np.sin(2 * np.pi * (rows[:, 2] + ahead) / 24 + rows[:, 3])
            # .55*A + .20*W has this variance since both innovations are independent.
            state = rows[:, 1, None] * state + .36 * cycle[:, None] + np.hypot(.55, .20) * rng.normal(size=state.shape)
            crossing[(crossing == 13) & (state > 0)] = ahead
        labels = np.searchsorted([1, 3, 6, 12], crossing, side='left')
        results.append(np.stack([(labels == category).mean(axis=1) for category in range(5)], axis=1))
    return np.concatenate(results)


def bayes_metrics(y, probability):
    priors = probability.mean(axis=0)
    adjusted = probability / priors
    five = float(adjusted.max(axis=1).mean() / 5)
    binary = np.column_stack((probability[:, 4], probability[:, :4].sum(axis=1)))
    binary_adjusted = binary / binary.mean(axis=0)
    return {'expected_balanced_accuracy_5': five,
            'observed_adjusted_balanced_accuracy_5': float(balanced_accuracy_score(y, adjusted.argmax(axis=1))),
            'expected_balanced_accuracy_12h': float(binary_adjusted.max(axis=1).mean() / 2),
            'observed_adjusted_balanced_accuracy_12h': float(balanced_accuracy_score(y < 4, binary_adjusted.argmax(axis=1))),
            'expected_class_priors': priors.tolist()}


def observed_accuracy_interval(groups, labels, decisions, classes):
    """Descriptive post-run uncertainty; resample independent chambers."""
    keys = np.unique(groups)
    totals = np.array([np.bincount(labels[groups == key], minlength=classes) for key in keys])
    correct = np.array([np.bincount(labels[(groups == key) & (labels == decisions)], minlength=classes) for key in keys])
    sample = np.random.default_rng(741108).integers(len(keys), size=(9999, len(keys)))
    denominator = totals[sample].sum(axis=1)
    numerator = correct[sample].sum(axis=1)
    valid = (denominator > 0).all(axis=1)
    balanced = (numerator[valid] / denominator[valid]).mean(axis=1)
    return np.quantile(balanced, [.025, .975]).tolist()


def run():
    evaluations = {}
    for label, seed in [('exploratory', TEST_SEED), ('fresh', 741105)]:
        data, metadata = episodes(seed, 40, True, 52 * HOURS, return_state=True)
        groups, target, _, _ = data
        probability = probabilities(metadata, ORACLE_SEED + (seed != TEST_SEED))
        # Smoothing only for finite-simulation log loss; probability metrics use original probabilities.
        observed = scores(target, (probability * DRAWS + .5) / (DRAWS + 2.5))
        metrics = bayes_metrics(target, probability)
        adjusted = probability / probability.mean(axis=0)
        binary = np.column_stack((probability[:, 4], probability[:, :4].sum(axis=1)))
        metrics['descriptive_observed_5_interval_95'] = observed_accuracy_interval(groups, target, adjusted.argmax(axis=1), 5)
        metrics['descriptive_observed_12h_interval_95'] = observed_accuracy_interval(groups, (target < 4).astype(int), (binary / binary.mean(axis=0)).argmax(axis=1), 2)
        metrics.update({'observed': observed, 'anchors': len(target), 'episodes': len(np.unique(groups)),
                        'classes': np.bincount(target, minlength=5).tolist()})
        evaluations[label] = metrics
    report = {'design': __doc__, 'evaluations': evaluations,
              'substantial_headroom': all(item['expected_balanced_accuracy_5'] >= .40 for item in evaluations.values())}
    if BASELINE.exists():
        baseline = json.loads(BASELINE.read_text(encoding='utf-8'))
        report['existing_matched_clean'] = baseline['evaluation']['clean']
        report['matched_pooled_rps_gap'] = baseline['evaluation']['clean']['robust']['rps'] - evaluations['exploratory']['observed']['rps']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('.local/aeab8-synthetic-oracle.json'))
    args = parser.parse_args()
    report = run()
    save_report(report, args.output)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
