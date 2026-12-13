import pytest

from lab.execution import ExecutionCosts
from scripts.evaluate_futures_direction import fill_price, settlement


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
