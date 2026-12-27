from datetime import datetime, UTC

import pytest

from lab.daily_rotation import DAY, replay
from lab.execution import ExecutionCosts
from scripts.evaluate_monthly_rotation import full_months, monthly_marks, summarize


def test_gain_lock_uses_previous_close_sells_at_actual_open_and_resets_in_february():
    first = int(datetime(2024, 1, 27, tzinfo=UTC).timestamp())
    bars = [{"time": first + i * DAY, "open": 100, "close": 100} for i in range(8)]
    bars[1]["close"] = 104
    bars[2]["open"] = 99
    bars[3]["close"] = 200
    result = replay({"A": bars}, 0, ["A"] * 7 + [None], ExecutionCosts(0), 250000, monthly_goal_pct=2)
    trades = result["trade_log"]
    assert [t["entry_utc"] for t in trades] == [first, first + 5 * DAY]
    assert trades[0]["exit_utc"] == first + 2 * DAY
    assert trades[0]["net_cents"] == pytest.approx(-1500)
    assert result["equity_cents"][2:5] == pytest.approx([248500] * 3)


def test_months_require_complete_utc_dates_and_measure_open_positions_across_boundaries():
    first = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp())
    bars = [{"time": first + i * DAY} for i in range(65)]
    periods = list(full_months(bars, 0, len(bars)))
    assert periods == [("2024-01", 0, 31), ("2024-02", 31, 60)]
    assert list(full_months(bars, 4, len(bars))) == [periods[1]]
    rows = monthly_marks([250000] * 30 + [275000] * 30 + [400000] * 5, periods, 0)
    assert [x["net_cents"] for x in rows] == [25000, 0]
    stats = summarize(rows)
    assert stats["positive"] == stats["flat"] == stats["at_least_two_pct"] == 1
    assert stats["mean_pct"] == pytest.approx(5)
