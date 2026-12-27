import pytest

from scripts.evaluate_monthly_coordinator import Allocator, EXPERTS, walk_forward, weight_month


def month(label, returns):
    row = lambda rate: dict(return_pct=rate, net_cents=rate*2500, fees_cents=0,
                            friction_cents=0, funding_cents=0, trades=1)
    return {"month": label, **{e: row(r) for e, r in zip(EXPERTS, returns, strict=True)}}


def test_current_month_cannot_change_its_allocation():
    history = [month("2025-12", [3, 1, -3])]
    first = month("2026-01", [-4, 8, 0])
    next_month = month("2026-02", [1, 2, 4])
    rows = walk_forward(history, [first, next_month], Allocator(1, 0, 1, False))
    changed = walk_forward(history, [month("2026-01", [10, -5, 0]), next_month], Allocator(1, 0, 1, False))
    assert rows[0]["weights"] == changed[0]["weights"] == {"momentum": 1}
    assert rows[1]["weights"] == {"slow_trend": 1}
    assert changed[1]["weights"] == {"momentum": 1}


def test_partial_portfolio_retains_cash_and_does_not_double_count_capital():
    row = weight_month(month("2026-01", [8, -2, 3]), {"momentum": .25, "breakout": .5})
    assert row["cash_share"] == .25
    assert row["return_pct"] == pytest.approx(3.5)
    assert row["net_cents"] == pytest.approx(8750)
    rows = walk_forward([month("2025-12", [-3, -2, 0])], [month("2026-01", [8, -2, 3])],
                        Allocator(3, .5, 2, True))
    assert rows[0]["cash_share"] == 1 and rows[0]["net_cents"] == 0
