"""Artificial multi-instrument diagnosis under simultaneous changes.

Four correlated observations share a Gaussian latent state. Independent
instrument noise is the assumed measurement model; some test worlds violate
it. Pairwise moments identify reliability only under that model. A tetrad
consistency check can mark a diagnosis inconclusive. No financial inputs.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from scripts.evaluate_walk_forward import save_report


COUNT = 1536
CALIBRATION = 600
REPEATS = 400
CASES = {
    'stable': (False, False, False, False),
    'conditional': (True, False, False, False),
    'measurement': (False, True, False, False),
    'combined': (True, True, False, False),
    'reference_change': (False, False, True, False),
    'combined_reference': (True, True, True, False),
    'correlated_noise': (False, False, False, True),
    'combined_correlated_noise': (True, True, False, True),
}


def sample(rng, mode):
    conditional, sensor, reference, correlated = CASES[mode]
    initial = rng.normal()
    state, _ = lfilter([np.sqrt(1 - .65**2)], [1., -.65], rng.normal(size=COUNT), zi=[.65 * initial])
    reliability = np.array([.85, .8, .75, .7])
    if sensor:
        reliability[0] *= .8
    if reference:
        reliability[1] *= .8
    noise = rng.normal(size=(COUNT, 4))
    if correlated:
        noise[:, 1] = .65 * noise[:, 0] + np.sqrt(1 - .65**2) * noise[:, 1]
    observed = state[:, None] * reliability + noise * np.sqrt(1 - reliability**2)
    strength = .6 * (.75 if conditional else 1.)
    label = strength * state + np.sqrt(1 - strength**2) * rng.normal(size=COUNT) > 0
    return np.corrcoef(np.column_stack((observed, label)), rowvar=False)


def measurements(matrix):
    estimated = []
    for instrument in range(4):
        others = [index for index in range(4) if index != instrument]
        values = [np.sqrt(max(0., matrix[instrument, a] * matrix[instrument, b] / max(matrix[a, b], 1e-8)))
                  for a, b in combinations(others, 2)]
        estimated.append(float(np.median(values)))
    reliability = np.asarray(estimated)
    outcome_strength = float(np.median(matrix[:4, 4] / np.maximum(reliability, 1e-8)))
    tetrads = [matrix[0, 1] * matrix[2, 3], matrix[0, 2] * matrix[1, 3], matrix[0, 3] * matrix[1, 2]]
    return np.array([reliability[0], outcome_strength, reliability[1], max(tetrads) - min(tetrads)])


def differences(rng, mode):
    before = sample(rng, 'stable')
    after = sample(rng, mode)
    old = measurements(before)
    new = measurements(after)
    two = np.array([before[0, 1] - after[0, 1], before[1, 4] - after[1, 4]])
    four = np.array([old[0] - new[0], old[1] - new[1], old[2] - new[2], new[3]])
    return two, four


def main():
    calibration_rng = np.random.default_rng(20270110)
    stable = [differences(calibration_rng, 'stable') for _ in range(CALIBRATION)]
    thresholds_two = np.quantile([row[0] for row in stable], .975, axis=0, method='higher')
    # Allocate the five-percent nominal budget across four checks.
    thresholds_four = np.quantile([row[1] for row in stable], .9875, axis=0, method='higher')
    evaluation_rng = np.random.default_rng(20270111)
    output = {}
    for mode, (conditional, sensor, ref_change, correlated) in CASES.items():
        rows = [differences(evaluation_rng, mode) for _ in range(REPEATS)]
        two = np.asarray([row[0] for row in rows]) > thresholds_two
        four = np.asarray([row[1] for row in rows]) > thresholds_four
        valid = ~four[:, 3]
        expected_two = np.array([sensor, conditional])
        expected_four = np.array([sensor, conditional, ref_change])
        output[mode] = {
            'two_instrument_exact_flags': float(np.mean(np.all(two == expected_two, axis=1))),
            'four_instrument_exact_flags_including_inconclusive': float(np.mean(valid & np.all(four[:, :3] == expected_four, axis=1))),
            'four_instrument_inconclusive': float(np.mean(~valid)),
            'four_instrument_flag_rates': {name: float(np.mean(valid & four[:, index])) for index, name in enumerate(('first_sensor', 'conditional', 'reference_sensor'))},
            'correlated_noise_violation': correlated,
        }
    save_report({'design': __doc__, 'thresholds_two': thresholds_two.tolist(), 'thresholds_four': thresholds_four.tolist(),
                 'results': output, 'calibration_repeats': CALIBRATION, 'test_repeats_per_scenario': REPEATS,
                 'observations_per_phase': COUNT,
                 'scope': 'Artificial factor-model identification; exact flags in correlated-noise worlds cannot validate causal attribution. Inconclusive is the desired structural warning there. No historical or market inference.'},
                Path('.local/synthetic-mixed-change-identification.json'))
    for mode, row in output.items():
        print(mode, row)


if __name__ == '__main__':
    main()
