import pytest

from lab.daily_rotation import DAY, Rotation, replay, rotation_targets
from lab.execution import ExecutionCosts


def bars(prices):
    return [{"open": price, "close": price, "time": i * DAY} for i, price in enumerate(prices)]


def test_daily_targets_use_only_prior_closes_and_wait_for_review():
    candles = {"A": bars([10, 11, 12, 1, 1, 1, 1]), "B": bars([10, 10, 10, 11, 12, 13, 14])}
    rule = Rotation(2, 2, 2)
    assert rotation_targets(candles, 3, 7, rule) == ["A", "A", "B", None]
    candles["B"][3]["close"] = 1000
    assert rotation_targets(candles, 3, 7, rule)[:2] == ["A", "A"]
    falling = {"A": bars([5, 4, 3, 2, 1])}
    assert rotation_targets(falling, 3, 5, rule) == [None, None]


def test_rotation_charges_both_sides_and_reinvests_only_the_sleeve():
    candles = {"A": bars([100, 120, 110]), "B": bars([50, 50, 55])}
    candles["A"][0]["close"] = 300  # Entry still pays the open.
    costs = ExecutionCosts(10, 4, 3)
    result = replay(candles, 0, ["A", "B", None], costs, 250000)
    expected = 150000 * (1.2 * 1.1 * costs.return_factor() ** 2 - 1)
    assert result["net_cents"] == pytest.approx(expected, abs=0.01)
    assert sum(t["net_cents"] for t in result["trade_log"]) == pytest.approx(expected)
    assert result["trades"] == 2 and result["drawdown_pct"] > 0
    flat = replay({"A": bars([50, 50, 50])}, 0, ["A", "A", None], costs, 250000)
    assert flat["trades"] == 1
    assert -flat["net_cents"] == pytest.approx(flat["fees_cents"] + flat["friction_cents"], abs=0.01)
    assert replay(candles, 0, [None] * 3, costs, 250000)["net_cents"] == 0
