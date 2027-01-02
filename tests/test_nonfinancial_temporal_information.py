import numpy as np

from scripts.audit_nonfinancial_temporal_information import (
    PAST, balanced_accuracy, statistical, temporal,
)


def test_statistics_are_invariant_to_time_permutation():
    rng = np.random.default_rng(16)
    data = rng.normal(size=(4, PAST, 3))
    shuffled = data[:, rng.permutation(PAST), :]
    np.testing.assert_allclose(statistical(data), statistical(shuffled), atol=1e-12)
    assert not np.allclose(temporal(data), temporal(shuffled))


def test_balanced_accuracy_counts_present_classes_equally():
    assert balanced_accuracy(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0])) == 0.5
