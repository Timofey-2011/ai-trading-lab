import pytest
from scripts.audit_synthetic_diagnostic_capacity import Capacity, direct_small_brute


@pytest.mark.parametrize('mode', ['exact','erasure','wrong_reading'])
def test_exact_tree_matches_independent_small_brute(mode):
    queries = ((0,), (1,), (0,1))
    masks = tuple(range(4))
    model = Capacity(mode, queries, masks)
    results = [model.optimal(budget) for budget in (1,2,3)]
    assert results == sorted(results)
    assert results == [direct_small_brute(mode, queries, masks, budget) for budget in (1,2,3)]
    assert sum(model.replay(index,3)[0] is not None for index in range(len(model.worlds))) == results[-1]
