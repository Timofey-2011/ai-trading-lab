import pytest

from lab.execution import ExecutionCosts
from scripts.carry_market_data import funding_mark
from scripts.check_five_percent_history import rolling
from scripts.evaluate_five_percent import ContractRule, PAIRS, contract_month, directions, portfolio_series, portfolios


def test_daily_cross_section_requires_breadth_and_cannot_see_entry_close():
    daily = {p: [{"close": x} for x in (100, 100, close, 100)] for p, close in zip(PAIRS, [80, 95, 110])}
    assert directions(daily, 3, 2, "breadth") == {PAIRS[0]: -1, PAIRS[1]: -1}
    daily[PAIRS[0]][3]["close"] = 200
    assert directions(daily, 3, 2, "spread") == {PAIRS[2]: 1, PAIRS[0]: -1}
    assert directions(daily, 3, 2, "spread_reversal") == {PAIRS[2]: -1, PAIRS[0]: 1}
    daily[PAIRS[1]][2]["close"] = 100
    assert directions(daily, 3, 2, "breadth") == {}


def test_flat_futures_only_earn_settlements_during_the_position():
    bars = [{"time": i * 3600, "close_time": (i+1) * 3600, "open": 100, "close": 100} for i in range(50)]
    funding = [{"time_ms": i * 3600000, "rate": .001, "mark": 100} for i in (1, 24, 49)]
    contracts = {p: {"trades": bars, "marks": [{"high": 100}] * 50, "funding": funding} for p in PAIRS}
    daily = {p: [{"close": 101}, {"close": 100}, {"close": 100}] for p in PAIRS}
    row = contract_month(daily, 2, contracts, ContractRule("breadth", 1, 3), ExecutionCosts(0))
    assert row["shorts"] == row["trades"] == 3
    assert row["net_cents"] == row["funding_cents"] == 300


def test_sleeves_share_one_budget_and_never_double_count_returns():
    assert all(sum(weights.values()) == pytest.approx(1) for weights in portfolios().values())
    months = [{"month": "2025-01", "components": {"a": {"net_cents": 25000}, "b": {"net_cents": -5000}}}]
    assert portfolio_series(months, {"a": .5, "b": .5}) == [
        {"month": "2025-01", "net_cents": 10000, "return_pct": 4}]


def test_missing_settlement_mark_requires_explicit_estimate_near_hour_start():
    row = {"fundingTime": 3_600_007, "markPrice": ""}
    with pytest.raises(ValueError):
        funding_mark(row, {3600: 100}, False)
    assert funding_mark(row, {3600: 100}, True) == {"mark": 100, "mark_source": "hourly-mark-open-estimate"}
    with pytest.raises(ValueError):
        funding_mark({**row, "fundingTime": 3_660_000}, {3600: 100}, True)
    assert funding_mark({**row, "markPrice": "101"}, {}, False) == {"mark": 101}


def test_all_overlapping_windows_include_first_last_and_exact_target():
    rows = [{"month": f"2026-0{i}", "return_pct": r} for i, r in enumerate([8, 4, 3, 0], 1)]
    result = rolling(rows, 3)
    assert (result["count"], result["at_target"]) == (2, 1)
    assert result["windows"][0] == {"start": "2026-01", "end": "2026-03", "mean_pct": 5}
    assert result["windows"][-1]["end"] == "2026-04"
