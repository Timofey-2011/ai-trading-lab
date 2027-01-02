import numpy as np

from scripts.audit_synthetic_calibration_shift import DELAY, previous_prevalence


def test_prior_estimate_ignores_labels_until_available():
    original = np.zeros(100, dtype=bool)
    changed = original.copy()
    changed[40:] = True
    old = previous_prevalence(original)
    new = previous_prevalence(changed)
    np.testing.assert_array_equal(old[:40+DELAY+1], new[:40+DELAY+1])
    assert new[40+DELAY+1] > old[40+DELAY+1]
