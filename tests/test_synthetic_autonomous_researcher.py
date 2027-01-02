import numpy as np

from scripts.audit_synthetic_autonomous_researcher import ACTIONS, BUDGET, INITIAL, choose, investigate, library


def test_active_query_maximizes_hypothesis_separation():
    tables = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 1]])
    action = choose(np.arange(4), [0, 1, 2], tables, "active", np.random.default_rng(1))
    assert action == 1


def test_investigator_respects_budget_and_never_accepts_inconsistent_table():
    tables = library()
    result = investigate(tables, tables[7], "active", np.random.default_rng(2))
    assert result["queries"] <= BUDGET
    if result["status"] == "accepted":
        assert result["exact"]
    constant = np.zeros((1, len(ACTIONS)), dtype=np.int8)
    outsider = constant[0].copy()
    outsider[INITIAL[0]] = 1
    rejected = investigate(constant, outsider, "active", np.random.default_rng(3))
    assert rejected["status"] == "outside_library"
    assert not rejected["exact"]
