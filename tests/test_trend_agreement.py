import numpy as np
import pytest

from scripts.evaluate_trend_agreement import Rule, attribution, targets


def test_exit_on_second_weak_review_and_no_future_confirmation():
    fast = np.array([[1], [1], [-1], [-1], [1], [1]], dtype=float)
    slow = np.ones_like(fast)
    rule = Rule(24, 1, .4, False, False)
    first = targets(fast, slow, 1, 6, rule)
    assert first[:, 0].tolist() == [1, 1, 1, 0, 1, 0]
    fast[3, 0] = 1
    modified = targets(fast, slow, 1, 6, rule)
    np.testing.assert_array_equal(first[:3], modified[:3])
    assert modified[3, 0] == 1


def test_attribution_reconciles_price_cost_and_funding():
    trades = [
        {"price_pnl_cents": -10, "cost_cents": 2, "funding_cents": 1, "net_cents": -11},
        {"price_pnl_cents": 1, "cost_cents": 2, "funding_cents": 0, "net_cents": -1},
        {"price_pnl_cents": 6, "cost_cents": 2, "funding_cents": -1, "net_cents": 3},
    ]
    result = attribution([{"trade_log": trades}])
    assert [group["number"] for group in result.values()] == [1, 1, 1]
    assert sum(group["net_cents"] for group in result.values()) == pytest.approx(-9)


def test_entry_confirmation_blocks_first_and_extended_signals_without_forcing_an_exit():
    fast = np.array([[.5], [.9], [.5], [.9], [.5]])
    slow = np.ones_like(fast)
    rule = Rule(24, 1, .4, False, True)
    got = targets(fast, slow, 1, 5, rule, confirm_entry=True, max_fast_score=.7)
    assert got[:, 0].tolist() == [0, 0, 1, 1, 0]


def test_entry_gate_leaves_held_position_to_its_original_exit():
    slow = np.array([[1], [1], [-1], [1], [1]], dtype=float)
    allowed = np.array([True, False, False, False, True])
    got = targets(slow, slow, 1, 5, Rule(24, 1, .4, False, True), entry_allowed=allowed)
    assert got[:, 0].tolist() == [1, 1, 0, 0, 0]


def test_intraday_exit_guard_closes_early_without_moving_entry_reviews():
    trend = np.ones((10, 1))
    guard = np.zeros_like(trend, dtype=bool)
    guard[2] = True
    result = targets(trend, trend, 1, len(trend), Rule(24, 4, .4, False, True),
                     exit_guard=guard, exit_review_hours=2)
    assert result[:, 0].tolist() == [1, 1, 0, 0, 1, 1, 1, 1, 1, 0]
