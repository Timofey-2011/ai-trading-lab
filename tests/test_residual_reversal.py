import numpy as np
import pytest

from lab.daily_rotation import DAY, replay
from lab.execution import ExecutionCosts
from lab.residual_reversal import Reversal, observations, schedule


def bars(prices):
    return [{"open": float(p), "close": float(p), "time": i * DAY, "close_time": (i + 1) * DAY}
            for i, p in enumerate(prices)]


def test_prior_market_fit_skips_shock_and_cannot_see_execution_bar():
    rng = np.random.default_rng(42)
    peer = rng.normal(0.001, 0.02, 90)
    noise = rng.normal(0.0, 0.002, len(peer))
    coin = 1.4 * peer + noise
    coin[70:74] -= 0.1
    candles = {p: bars(100 * np.exp(np.r_[0, np.cumsum(r)])) for p, r in (
        ("A", coin), ("B", peer), ("C", peer))}
    signals = observations(candles, 4)
    record = signals[75]["A"]
    assert record["beta"] == pytest.approx(np.polyfit(peer[10:70], coin[10:70], 1)[0])
    assert record["z"] > 10 and 0 < record["fraction"] < 1
    candles["A"][75]["close"] *= 2
    assert observations(candles, 4)[:76] == signals[:76]


def test_recovery_exits_next_open_and_partial_cash_survives():
    candles = {p: bars([100] * 73) for p in ("A", "B", "C")}
    candles["A"][67]["close"] = 110
    candles["A"][68]["open"] = 108
    signals = [{} for _ in range(73)]
    signals[66]["A"] = {"z": 2, "fraction": 0.5, "gap": -0.1, "alpha": 0, "beta": 1}
    rule = Reversal(4, 1, 10)
    targets, fractions, events = schedule(candles, signals, 66, 73, rule)
    assert targets == ["A", "A", None, None, None, None, None]
    assert events[0]["exit_reason"] == "half_recovery"
    costs = ExecutionCosts(10, 4, 3)
    result = replay(candles, 66, targets, costs, 250000, entry_fractions=fractions)
    expected = 75000 * (1.08 * costs.return_factor() - 1)
    assert result["net_cents"] == pytest.approx(expected, abs=0.01)
    assert result["trade_log"][0]["net_cents"] == pytest.approx(expected)
