import numpy as np

from scripts import audit_synthetic_bounded_equivalence_verification as verification
from scripts.audit_synthetic_hidden_state_abstraction_learning import distinguish


def test_complete_suite_certifies_and_finds_counterexample(monkeypatch):
    monkeypatch.setattr(verification, 'MAX_STATES', 2)
    machine = np.array([[1, 0, 0], [1, 1, 0]]), np.array([0, 1])
    query = verification.BudgetMembership(machine, 100)
    assert verification.check(machine, query) is None
    changed = machine[0], np.array([1, 0])
    wrong_query = verification.BudgetMembership(changed, 100)
    witness = verification.check(machine, wrong_query)
    assert witness is not None
    assert verification.output(machine, witness) != verification.output(changed, witness)


def test_isolated_exception_has_expected_shortest_witness():
    baseline = np.array([[(i+1) % 4]*3 for i in range(4)]), np.array([1, 0, 0, 0])
    word = (2, 1, 0, 2, 1, 0, 2)
    rare = verification.rare_machine(word)
    assert distinguish(baseline, rare)[0] == word
    assert verification.output(baseline, word + (0,)) == verification.output(rare, word + (0,))
