import numpy as np
import pytest

from scripts.evaluate_coordinator_month_carry import carry_savings, keep_open_positions
from scripts.evaluate_coordinator_netting import execution_cost
from scripts.evaluate_spot_vs_futures import STRESS


def test_settlement_gap_continues_existing_trade_until_first_exit():
    original = np.zeros((10, 2), dtype=int)
    original[1:4, 0] = 1
    extended = original.copy()
    extended[4:8] = [[1, -1], [1, -1], [0, -1], [1, -1]]

    plan = keep_open_positions(original, extended, last=5, boundary=9)

    np.testing.assert_array_equal(plan[:4], original[:4])
    np.testing.assert_array_equal(plan[4:8], [[1, 0], [1, 0], [0, 0], [0, 0]])


def test_boundary_only_offsets_matching_side_at_the_smaller_scaled_size():
    exits = {(0, 0, 1): (4, 100), (0, 1, -1): (2, 200)}
    entries = {(0, 0, 1): (3, 100), (0, 1, 1): (2, 200)}

    saved, matched = carry_savings(exits, entries, capital_ratio=.5)

    assert matched == 1
    assert saved == pytest.approx(execution_cost(2, 100, STRESS)+execution_cost(-2, 100, STRESS))
