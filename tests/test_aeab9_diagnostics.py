"""Focused regressions for the synthetic AEAB-9 numerical diagnostics."""

import numpy as np

from scripts.audit_aeab9_first_stage import observed_interval
from scripts.audit_aeab9_predictability_map import make_survival, true_oracle
from scripts.audit_aeab9_schedule_observable import route


def test_chamber_bootstrap_omits_replicates_without_all_classes():
    groups = np.arange(5)
    labels = np.arange(5)
    before = np.zeros(5, dtype=int)
    after = labels.copy()
    draws = np.array([[0, 0, 0, 0, 0], [0, 1, 2, 3, 4]])
    np.testing.assert_allclose(observed_interval(groups, labels, before, after, draws), [.8, .8])


def test_schedule_cooldown_and_positive_state_route_preserve_mass():
    raw = np.zeros((1, 2, 12, 4))
    raw[0, 1, 0, 0] = .25  # accepted negative anchor, next cooldown 11
    raw[0, 1, 1, 1] = .15  # blocked negative anchor, next cooldown zero
    raw[0, 0, 0, 0] = .20  # no previous positive, no anchor
    raw[0, 0, 3, 3] = .40  # positive makes seen-high true, next cooldown 2
    routed = route(raw)
    assert np.isclose(routed.sum(), 1)
    assert np.isclose(routed[0, 1, 11, 0], .25)
    assert np.isclose(routed[0, 1, 0, 1], .15)
    assert np.isclose(routed[0, 0, 0, 0], .20)
    assert np.isclose(routed[0, 1, 2, 3], .40)
    assert np.isclose(route(raw, -1).sum(), .60)
    assert np.isclose(route(raw, 1).sum(), .40)


def test_grid_oracle_normalizes_and_respects_first_crossing_order():
    lookup = make_survival(.75, 1., bins=64)
    probabilities = true_oracle(np.array([-3., -1., -.01]), np.array([4, 4, 4]), lookup, .75)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
    assert np.all(probabilities >= 0)
    assert np.all(np.diff(probabilities[:, 0]) > 0)
