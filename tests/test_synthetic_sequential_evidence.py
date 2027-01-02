import random

import pytest

from scripts.audit_synthetic_sequential_evidence import (
    BLOCKS, BUDGET, WORLDS, PublicDocument, ReadSession, make_episode,
    investigate, optimal_action,
)


def test_exact_planner_and_static_limit():
    assert optimal_action(WORLDS, tuple(range(6)), BUDGET) == (30, 0)
    assert optimal_action(WORLDS, BLOCKS, BUDGET)[0] == 24


def test_counterfactual_route_changes_actual_queries():
    doc = PublicDocument('test', ('origin', 'a', 'b', 'c', 'd', 'e'), (False,) * 6)
    for route, defect in [((1, 2, 3), 3), ((3, 4, 5), 5)]:
        episode, edges = make_episode(doc, route, defect, random.Random(22))
        reader = ReadSession(doc, episode, edges)
        witness, plan = investigate(reader, 'active', random.Random(2))
        assert witness.block == defect
        assert plan == route
        assert reader.trace == [0, *route]
        with pytest.raises(ValueError):
            reader.read(1)
