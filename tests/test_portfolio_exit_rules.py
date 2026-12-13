import pytest

from lab.day_exit_rules import exit_reason
from lab.market_day import step_day
from scripts.evaluate_matched_entries import portfolio_state
from scripts.evaluate_portfolio_exits import TEST, VALIDATION


def test_exit_rule_selection_and_holdout_are_chronological():
    assert max(VALIDATION) < min(TEST)


def test_targets_trail_and_loss_cut_require_their_own_conditions():
    assert exit_reason("break_even", 0, 0, 1) is None
    assert exit_reason("break_even", 1, 1, 1)
    assert exit_reason("profit_5", 5, 5, 1) is None
    assert exit_reason("step_down", 8, 8, 3) is None
    assert exit_reason("step_down", 8, 8, 4)
    assert exit_reason("step_down", 2, 8, 8)
    assert exit_reason("trail", 6, 11, 6) is None
    assert exit_reason("trail", 6, 12, 6)
    assert exit_reason("profit_or_cut", -55, 0, 5) is None
    assert exit_reason("profit_or_cut", -55, 0, 6)


def test_portfolio_exit_observes_close_and_scores_next_open():
    pair = "BTCUSDT"
    setup = {"warmup": 0, "count": 16, "interval": "5m", "horizon": 12, "fee_bps": 10}
    bars = [{"open": 100, "close": 100, "time": i * 300, "close_time": (i + 1) * 300}
            for i in range(setup["count"])]
    bars[1]["close"] = 101
    bars[2]["open"] = 99
    day = {"setup": setup, "candles": {pair: bars}, "cursor": 0,
           "state": {"cash": 250000, "orders": [], "positions": {}, "fees": 0}}
    up = {pair: {"vote": "up", "up": 3, "down": 0, "strength": 0}}
    skip = {pair: {**up[pair], "vote": "skip"}}
    day["state"], _ = step_day(day, observed_votes=up, portfolio_exit="break_even")

    day["cursor"] = 1
    next_state, event = step_day(day, observed_votes=skip, portfolio_exit="break_even")
    assert [fill["side"] for fill in event["fills"]] == ["buy"]
    assert [order["side"] for order in event["orders"]] == ["sell"]
    revised = [*bars[:2], {**bars[2], "open": 300}, *bars[3:]]
    assert step_day({**day, "candles": {pair: revised}}, observed_votes=skip,
                    portfolio_exit="break_even") == (next_state, event)

    day["cursor"], day["state"] = 2, next_state
    result, event = step_day(day, observed_votes=skip, portfolio_exit="break_even")
    assert event["fills"][0]["price"] == 99 and event["fills"][0]["result"] < 0
    assert not result["positions"]


@pytest.mark.parametrize(("mode", "rule"), [("exit_timer_12", None), ("exit_profit_or_cut", "profit_or_cut")])
def test_terminal_exit_modes_match_research_portfolios(monkeypatch, mode, rule):
    pair = "BTCUSDT"
    setup = {"budget": 250000, "warmup": 0, "count": 28, "interval": "5m", "horizon": 12, "fee_bps": 10}
    bars = [{"open": 100 + 0.1 * i, "close": 100 + 0.1 * i, "time": i * 300,
             "close_time": (i + 1) * 300} for i in range(setup["count"])]
    data = {pair: bars}

    def votes(observed, interval):
        direction = "down" if len(observed) in (4, 5) else "up"
        return {"vote": direction, "up": 5 if direction == "up" else 0,
                "down": 0 if direction == "up" else 5, "strength": 0}

    monkeypatch.setattr("lab.market_day.market_votes", votes)
    history = [{pair: votes(bars[:i + 1], "5m")} for i in range(setup["count"])]
    schedule = {(index, pair) for index in range(setup["count"] - 13) if history[index][pair]["vote"] == "up"}
    expected, _ = portfolio_state((setup, data, history, []), schedule, portfolio_exit=rule)
    day = {"setup": {**setup, "exit_policy": mode}, "candles": data,
           "state": {"cash": setup["budget"], "orders": [], "positions": {}, "fees": 0}}
    for cursor in range(setup["count"]):
        day["cursor"] = cursor
        day["state"], _ = step_day(day)
    assert day["state"]["equity"] == expected["equity"]
    assert [(fill["side"], fill["at"], fill["result"]) for fill in day["state"]["fills"]] == [
        (fill["side"], fill["at"], fill["result"]) for fill in expected["fills"]
    ]
