import numpy as np

from scripts.audit_synthetic_counterexample_researcher import MASK, candidates, contradiction, investigate


def test_contradiction_certificate_is_inclusion_minimal():
    tables = np.array([0, MASK], dtype=np.int64)
    witness = contradiction(tables, {0: 0, 1: 1, 2: 1})
    assert not len(candidates(tables, witness))
    assert len(witness) == 2


def test_conditional_acceptance_still_has_distinct_unrestricted_explanations():
    tables = np.array([0], dtype=np.int64)
    result = investigate({0: 0, 3: 0}, [tables], lambda action: 0, 'original', np.random.default_rng(1))
    assert result['status'] == 'conditional_acceptance'
    assert result['table'] == 0
    a, b = result['ambiguity_certificate']
    assert a != b
    assert all((value >> action) & 1 == answer for value in (a, b) for action, answer in result['observed'].items())


def test_contradiction_triggers_expansion_without_hidden_access():
    calls = []
    def oracle(action):
        calls.append(action)
        return 1
    stages = [np.array([0], dtype=np.int64), np.array([0, MASK], dtype=np.int64)]
    result = investigate({0: 1}, stages, oracle, 'adaptive_active', np.random.default_rng(2))
    assert result['expansions'] == 1
    assert result['table'] == MASK
    assert len(calls) == result['queries'] == 2
