import random

import numpy as np
import pytest

from lab.execution import ExecutionCosts
from lab.intraday_evolution import HOUR, HourlyMarket, SpotExecution, confirmed_targets, replay_month
from scripts.evaluate_futures_direction import fill_price, settlement
from scripts.evaluate_intraday_evolution import EQUAL, next_population


def contracts():
    rows = []
    for i in range(220):
        price = 100 + i * .015 + np.sin(i * .15)
        rows.append({"time": i*HOUR, "open": price, "close": price+.1, "low": price-.2, "high": price+.3, "volume": 10+i})
    return {"A": {"trades": rows, "marks": [dict(row) for row in rows],
                  "funding": [{"time_ms": (i*HOUR)*1000+offset, "rate": -.002 if i % 2 else .001, "mark": 105}
                              for i, offset in ((180, 0), (180, 4), (182, 0), (184, 10), (187, 0))]}}


def test_fills_match_sequential_settlement_including_funding_and_switches():
    archive = contracts()
    market = HourlyMarket(archive)
    desired = np.zeros_like(market.opens, dtype=int)
    desired[179:181] = 1
    desired[181:184] = -1
    desired[185] = 1
    costs, cash = ExecutionCosts(5, 4, 3), 250000.0
    got = replay_month(market, desired, 180, 187, 1, costs, cash, details=True)
    for left, right, side in ((180, 182, 1), (182, 185, -1), (186, 187, 1)):
        margin = .6*cash / (1+float(costs.fee_rate))
        fill = fill_price(market.opens[left, 0], side, costs)
        position = {"at": left*HOUR, "direction": side, "entry_price": fill, "units": margin/fill}
        net, _, _ = settlement(position, market.opens[right, 0], archive["A"]["funding"], right*HOUR, costs)
        cash += net - margin*float(costs.fee_rate)
    assert got["trades"] == 3
    assert got["net_cents"] == pytest.approx(cash-250000)
    assert got["fees_cents"] > 0 and got["friction_cents"] > 0 and got["drawdown_pct"] > 0


def test_spot_long_switches_to_futures_short_at_distinct_quotes_and_keeps_short_funding():
    market = HourlyMarket(contracts())
    target = np.zeros_like(market.opens, dtype=int)
    target[179:181] = 1
    target[181:184] = -1
    opens = market.opens.copy()
    opens[180, 0] = 90
    opens[182, 0] = 99
    spot = SpotExecution(market.times, opens, opens)
    result = replay_month(market, target, 180, 185, 1, ExecutionCosts(0), 250000,
                          margin_share=1, details=True, fill_details=True, spot_longs=spot)
    long, short = result["trade_log"]
    assert (long["venue"], long["entry_reference"], long["exit_reference"], long["funding_cents"]) == (
        "spot", 90, 99, 0)
    assert short["venue"] == "futures"
    assert short["entry_reference"] == market.opens[182, 0]
    assert short["exit_reference"] == market.opens[185, 0]
    assert short["funding_cents"] == pytest.approx(short["quantity"]*.105)
    assert short["quantity"]*short["entry_reference"] == pytest.approx(275000)

    spot_with_fee = SpotExecution(market.times, opens, opens, ExecutionCosts(100))
    with_fee = replay_month(market, target, 180, 185, 1, ExecutionCosts(0), 250000,
                            margin_share=1, details=True, fill_details=True, spot_longs=spot_with_fee)
    long, short = with_fee["trade_log"]
    spot_cash = 250000*99*.99/(90*1.01)
    assert long["net_cents"] == pytest.approx(spot_cash-250000)
    assert short["quantity"]*short["entry_reference"] == pytest.approx(spot_cash)
    assert short["cost_cents"] == 0

    permitted = np.ones_like(opens, dtype=bool)
    permitted[179, 0] = False
    conditional = SpotExecution(market.times, opens, opens, ExecutionCosts(100), permitted)
    routed = replay_month(market, target, 180, 185, 1, ExecutionCosts(0), 250000,
                          margin_share=1, details=True, fill_details=True, spot_longs=conditional)
    first_fill = routed["trade_log"][0]
    assert first_fill["venue"] == "futures"
    assert first_fill["entry_reference"] == market.opens[180, 0]
    assert first_fill["exit_reference"] == market.opens[182, 0]
    assert first_fill["funding_cents"] != 0


def test_features_and_confirmations_only_see_completed_hours():
    archive = contracts()
    before = HourlyMarket(archive).signals(EQUAL)
    for bar in archive["A"]["trades"][190:]:
        bar["close"] *= 1.5
    np.testing.assert_equal(HourlyMarket(archive).signals(EQUAL)[:190], before[:190])
    proposed = np.array([[1], [1], [-1], [1], [-1], [-1], [0], [0]])
    assert confirmed_targets(proposed).ravel().tolist() == [0, 1, 1, 1, 1, -1, -1, 0]


def test_search_generation_is_unique_reproducible_and_mutates_parents():
    first = next_population(random.Random(2), 24, set(), [EQUAL])
    assert first == next_population(random.Random(2), 24, set(), [EQUAL])
    assert len(set(first)) == 24
    assert all(p.trend_weight+p.fast_weight+p.pullback_weight+p.volume_weight > 0 for p in first)


def test_unchanged_target_avoids_churn_and_short_buffer_is_checked():
    archive = contracts()
    market = HourlyMarket(archive)
    desired = -np.ones_like(market.opens, dtype=int)
    args = (market, desired, 180, 193)
    settings = (ExecutionCosts(5, 4, 3), 250000)
    assert replay_month(*args, 1, *settings) == replay_month(*args, 12, *settings)
    assert replay_month(*args, 1, *settings)["trades"] == 1
    market.high_marks[185, 0] *= 3
    with pytest.raises(ValueError, match="forced-close"):
        replay_month(*args, 1, *settings)


def test_forced_short_closes_at_first_breach_and_ignores_later_marks_and_funding():
    market = HourlyMarket(contracts())
    market.opens[:, 0] = 100
    market.marks[:, 0] = 100
    market.high_marks[:, 0] = 100
    market.funding[:, 0] = 0
    market.funding_at_close[:, 0] = 0
    market.adverse_receipts[:, 0] = 0
    market.high_marks[181:183, 0] = [190, 250]
    market.funding[182:, 0] = 30
    target = -np.ones_like(market.opens, dtype=int)
    result = replay_month(market, target, 180, 193, 1, ExecutionCosts(0), 250000,
                          details=True, forced_close=True)
    assert result["trades"] == 1
    assert result["funding_cents"] == 0
    assert result["net_cents"] == pytest.approx(-135000)
    event, = result["forced_closes"]
    assert event["trigger_hour_utc"] == 181 * HOUR
    assert event["execution_reference"] == 190
    assert result["drawdown_pct"] == pytest.approx(54)
