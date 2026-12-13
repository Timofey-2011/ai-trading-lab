from types import SimpleNamespace

from scripts.evaluate_rebound_confirmation import rebound_entries


def test_rebound_confirmation_queues_only_after_the_next_candle_closes():
    pair = "BTCUSDT"
    prices = [110, 108, 105, 100, 103, 104] + [104] * 19
    day = SimpleNamespace(
        setup={"warmup": 4, "count": 21},
        candles={pair: [{"close": price} for price in prices]},
        votes=[{pair: {"vote": "up" if index == 0 else "skip"}} for index in range(21)],
    )
    assert rebound_entries(day) == ({(0, pair)}, {(1, pair)}, {(0, pair)})
    day.candles[pair][5]["close"] = 102
    assert rebound_entries(day) == ({(0, pair)}, set(), set())
