from copy import deepcopy

from lab.daily_rotation import DAY, rotation_targets
from lab.rotation_agents import BASE, Agents, coordinate


def bars(prices):
    return [{"open": price, "close": price, "time": i * DAY} for i, price in enumerate(prices)]


def test_specialists_rank_sustained_growth_and_ignore_execution_bar():
    candles = {"A": bars([100] * 59 + [180] * 11), "B": bars(list(range(100, 170))),
               "C": bars([100] * 70)}
    assert rotation_targets(candles, 60, 70, BASE) == coordinate(candles, 60, 70, Agents())[0]
    assert coordinate(candles, 60, 70, Agents())[0][0] == "A"
    agents = Agents(persistence=True, breadth=True)
    targets, fractions, decisions = coordinate(candles, 60, 70, agents)
    assert targets[0] == "B" and fractions[0] == 1
    modified = deepcopy(candles)
    modified["C"][60]["close"] *= 20
    assert coordinate(modified, 60, 70, agents)[2][0] == decisions[0]
    assert targets[-1] is None


def test_isolated_leader_is_vetoed_or_sized_and_channel_exit_waits_for_closed_bar():
    prices = list(range(100, 170))
    prices[62] = 50
    candles = {"A": bars(prices), "B": bars([100] * 70), "C": bars([100] * 70)}
    targets, _, decisions = coordinate(candles, 60, 70, Agents(breadth=True))
    assert targets[0] is None and decisions[0]["action"] == "breadth_veto"
    targets, fractions, _ = coordinate(candles, 60, 70, Agents(sizing=True, early_exit=True))
    assert targets[:7] == ["A"] * 3 + [None] * 4
    assert fractions[:7] == [0.5] * 3 + [0.0] * 4
