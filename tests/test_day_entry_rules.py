import pytest

from lab.day_entries import ENTRY_LABELS, entry_signal
from lab.market_day import step_day


def bars(prices):
    return [{"open": price, "close": price, "low": price - 0.5, "high": price + 0.5,
             "time": index * 300, "close_time": (index + 1) * 300}
            for index, price in enumerate(prices)]


@pytest.mark.parametrize(("policy", "prices"), [
    ("entry_rebound", [100] * 9 + [99.5, 99, 98.5, 98, 99]),
    ("entry_continuation", [100] * 7 + [101, 102, 102.5, 102.2, 102, 102.1, 103]),
    ("entry_breakout", [100] * 13 + [101]),
])
def test_entry_rule_confirms_from_closed_candles(policy, prices):
    data = bars(prices)
    assert entry_signal(data, policy)
    assert not entry_signal(data[:-1], policy)
    assert not entry_signal(data[:-1] + bars([prices[-2]]), policy)


@pytest.mark.parametrize("policy", ENTRY_LABELS)
def test_entry_modes_use_next_open_and_full_twelve_bar_horizon(monkeypatch, policy):
    monkeypatch.setattr("lab.market_day.entry_signal", lambda *_: True)
    setup = {"warmup": 14, "count": 16, "interval": "5m", "horizon": 12, "fee_bps": 10, "exit_policy": policy}
    pair = "BTCUSDT"
    data = {pair: bars([100 + index / 10 for index in range(30)])}
    day = {"setup": setup, "candles": data,
           "state": {"cash": 100000, "positions": {}, "orders": [], "fees": 0}}
    for cursor in range(setup["count"]):
        day["cursor"] = cursor
        day["state"], event = step_day(day)
        if cursor == 0:
            assert event["orders"][0]["reason"].startswith(ENTRY_LABELS[policy])
        if cursor == 1:
            assert event["fills"][0]["price"] == data[pair][15]["open"]
        if cursor == 13:
            assert event["fills"][0]["price"] == data[pair][27]["open"]
        if cursor >= 3:
            assert all(order["side"] == "sell" for order in event["orders"])
    assert len(day["state"]["fills"]) == 2 and not day["state"]["positions"]
