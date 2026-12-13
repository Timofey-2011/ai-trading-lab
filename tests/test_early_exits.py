from scripts.evaluate_early_exits import exit_outcomes
from scripts.evaluate_matched_entries import HORIZON


def test_early_exit_triggers_on_close_but_scores_next_open():
    bars = [{"open": 100.0, "close": 100.0, "high": 100.0, "low": 99.0}
            for _ in range(HORIZON + 1)]
    bars[0]["high"] = 110
    bars[1]["close"] = bars[1]["high"] = 101
    bars[2]["open"] = 98
    outcomes, peak, trough, open_peak = exit_outcomes(bars, 0, 0.001)
    assert outcomes[0][1] == outcomes[5][1] == 2
    assert outcomes[0][0] < outcomes["timer"][0] < 0
    assert peak > 0 and trough < 0 and open_peak < 0
