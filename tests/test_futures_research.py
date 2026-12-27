from datetime import date

import pytest

from lab.day_rl import new_checkpoint
from lab.execution import ExecutionCosts
from scripts.evaluate_futures_direction import PAIRS, WARMUP, fill_price, replay, settlement
from scripts.evaluate_futures_slow_ensemble import WARMUP as HOURLY_WARMUP, Rule, ballots, proposals


@pytest.mark.parametrize("direction, exit_price, expected", [(1, 110, 9.785055), (-1, 90, 9.814955)])
def test_futures_markets_charge_the_spread_in_both_directions(direction, exit_price, expected):
    costs = ExecutionCosts(10, 4, 3)
    position = {"direction": direction, "entry_price": fill_price(100, direction, costs), "units": 1, "at": 100}
    net, funding, exit_fee = settlement(position, exit_price, [], 200, costs)
    assert net == pytest.approx(expected)
    assert funding == 0
    assert exit_fee > 0


def test_positive_funding_moves_from_longs_to_shorts_at_settlement():
    rates = [{"time_ms": 100_000, "rate": .01, "mark": 105},
             {"time_ms": 150_000, "rate": .01, "mark": 100},
             {"time_ms": 200_001, "rate": .01, "mark": 100}]
    position = {"direction": 1, "entry_price": 100, "units": 2, "at": 100}
    _, long_funding, _ = settlement(position, 100, rates, 200, ExecutionCosts(0))
    _, short_funding, _ = settlement({**position, "direction": -1}, 100, rates, 200, ExecutionCosts(0))
    assert long_funding == -2 and short_funding == 2


def test_frozen_futures_policy_controls_next_open_execution_without_updates():
    day, pair = date(2026, 12, 3), PAIRS[0]
    open_prices = [90, 100, 100, 105, 80, 100, 100, 100]
    bars = [{"time": 300 * index, "close_time": 300 * (index + 1), "open": price, "close": 100}
            for index, price in enumerate([100] * WARMUP + open_prices)]
    snapshots = {name: {"bars": bars, "funding": []} for name in PAIRS}
    votes = [{name: {"vote": "skip", "up": 0, "down": 0, "strength": 0} for name in PAIRS}
             for _ in open_prices]
    votes[0][pair] = {"vote": "up", "up": 3, "down": 0, "strength": 20}
    votes[2][pair] = {"vote": "down", "up": 0, "down": 3, "strength": 20}
    checkpoint = new_checkpoint({"updates": 100})
    settings = {"horizon": 3, "entry_cutoff": 4, "signal_exits": True}

    active = replay(day, snapshots, votes, ("up",), ExecutionCosts(0), frozen_policy=checkpoint, **settings)
    assert active["net"] == pytest.approx(25)
    assert active["trades"] == 1
    assert active["rl_updates"] == 0

    checkpoint["q"] = {"1:0:0:0:1:0": {"ensemble": -1}}
    flat = replay(day, snapshots, votes, ("up",), ExecutionCosts(0), frozen_policy=checkpoint, **settings)
    assert flat["net"] == flat["trades"] == flat["rl_updates"] == 0
    assert checkpoint["q"] == {"1:0:0:0:1:0": {"ensemble": -1}}


def test_slow_ensemble_votes_use_only_closed_history_and_allow_full_hold():
    count = 50
    pair = PAIRS[0]
    dates = [{"close": 100 + index} for index in range(HOURLY_WARMUP + count)]
    rule = Rule((12, 48, 168), "trend", "both", 3, 24)
    original = list(ballots({pair: {"bars": dates}}, rule.lookbacks))
    changed = [{"close": 100} if index > HOURLY_WARMUP + 12 else bar for index, bar in enumerate(dates)]
    updated = list(ballots({pair: {"bars": changed}}, rule.lookbacks))
    assert updated[:2] == original[:2]
    assert updated[2:] != original[2:]
    assert proposals(original, rule, count) == [(index, pair, "up", 3) for index in (0, 12, 24)]
