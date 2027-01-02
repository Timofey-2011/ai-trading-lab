import numpy as np

from scripts.audit_synthetic_autonomous_researcher import ACTIONS, INITIAL
from scripts.audit_synthetic_optimal_researcher import ExactResearcher, verify_tree


def test_exact_tree_matches_small_exhaustive_known_case():
    actions = [i for i in range(len(ACTIONS)) if i not in INITIAL]
    tables = np.zeros((4, len(ACTIONS)), dtype=np.int8)
    tables[:, actions[0]] = [0, 0, 1, 1]
    tables[:, actions[1]] = [0, 1, 0, 1]
    researcher = ExactResearcher(tables)
    state = (1 << len(tables)) - 1
    assert researcher.optimal(state, 1) == 0
    assert researcher.optimal(state, 2) == 4
    tree = researcher.tree(state, 2)
    assert verify_tree(tables, list(range(4)), tree, 2) == 4
