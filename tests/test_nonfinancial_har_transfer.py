import numpy as np

from scripts.audit_nonfinancial_har_transfer import make_episode, repair, feature_matrix


def test_clean_data_unchanged():
    original = np.arange(6*128, dtype=float).reshape(6,128)
    damaged, episode, faults = make_episode(original, 'clean', np.random.default_rng(42), False)
    assert not faults
    for active in (False, True):
        recovered, certificates = repair(damaged, episode, active)
        assert not certificates
        np.testing.assert_array_equal(recovered, original)


def test_fault_witnesses_and_finite_features():
    original = np.arange(6*128, dtype=float).reshape(6,128)
    rng = np.random.default_rng(42)
    count = 0
    for i in range(40):
        damaged, episode, faults = make_episode(original, str(i), rng, True)
        for active in (False, True):
            recovered, certificates = repair(damaged, episode, active)
            assert all(faults[q] == predicate for q,predicate in certificates.items())
            assert np.isfinite(feature_matrix(recovered[None])).all()
            count += len(certificates)
    assert count > 0
