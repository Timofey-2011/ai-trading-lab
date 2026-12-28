import pytest

from scripts.evaluate_monthly_coordinator import Allocator, EXPERTS, walk_forward, weight_month
from scripts import observe_coordinator_forward as forward


def test_forward_snapshot_does_not_duplicate_or_revise_previous_observations(tmp_path, monkeypatch):
    journal = tmp_path / "forward.jsonl"
    start = forward.STOP - 3 * forward.HOUR
    points = [[start, 1000., 800.], [start + forward.HOUR, 1010., 800.]]

    def snapshot(cutoff):
        return {"end": cutoff, "source": "virtual-test",
                "portfolios": {forward.JOINT_TREND_MODE: {"points": [p for p in points if p[0] <= cutoff]}}}

    monkeypatch.setattr(forward, "build", snapshot)
    recorded_at = [start + 90]
    monkeypatch.setattr(forward, "server_time", lambda: recorded_at[0])
    assert forward.capture(start + 90, journal)["baseline"]
    assert forward.capture(start + 120, journal) is None
    recorded_at[0] = start + forward.HOUR + 90
    second = forward.capture(start + forward.HOUR + 90, journal)
    assert second["forward_return_pct"] == pytest.approx(1.)
    assert second["previous_unchanged"]
    assert second["verified_prior_observations"] == 1
    points[0][2] = 700.
    points.append([start + 2 * forward.HOUR, 1020., 800.])
    recorded_at[0] = start + 2 * forward.HOUR + 90
    with pytest.raises(ValueError, match="revised"):
        forward.capture(start + 2 * forward.HOUR + 90, journal)
    assert len(forward.read_journal(journal)) == 2


def test_forward_status_excludes_missing_and_late_hours_from_timely_coverage():
    start = forward.STOP - 4 * forward.HOUR
    observations = [
        {'cutoff_utc': start, 'recorded_at_utc': start + 120, 'equity_cents': 1000.},
        {'cutoff_utc': start + forward.HOUR, 'recorded_at_utc': start + forward.HOUR + 120,
         'equity_cents': 990.},
        {'cutoff_utc': start + 3 * forward.HOUR, 'recorded_at_utc': start + 3 * forward.HOUR + 601,
         'equity_cents': 980.},
    ]
    status = forward.journal_status(observations, start + 4 * forward.HOUR)
    assert status['elapsed_hours'] == 3
    assert status['missing_hours'] == 1
    assert status['timely_hours'] == 1
    assert status['late_hours'] == 1
    assert status['timely_coverage_pct'] == pytest.approx(100 / 3)
    assert status['unobserved_closed_hours_since_last'] == 1
    assert status['snapshot_return_pct'] == pytest.approx(-2.)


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
