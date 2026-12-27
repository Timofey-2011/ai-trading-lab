import numpy as np
import pytest
from fastapi.testclient import TestClient

from lab.carry_research import BasisRule, CarryRule, rebalance_signal, simulate
from lab.main import create_app
from lab.trend_research import HOUR, WARMUP, signal_grid
from scripts.evaluate_delivery_basis import choose_entry
from scripts.evaluate_spot_vs_futures import SMALL_LOSS_CENTS, summarize


def test_hourly_trend_signals_ignore_later_candles():
    rows = [{"close": 100 + i * .01 + (i % 3) * .001} for i in range(WARMUP + 12)]
    changed = rows[:WARMUP + 1] + [{"close": 1}] * 11
    before = signal_grid({"BTCUSDT": rows}, 12, 168)
    after = signal_grid({"BTCUSDT": changed}, 12, 168)
    assert (0, "BTCUSDT") in before["trend"]
    assert before["trend"][0, "BTCUSDT"] == after["trend"][0, "BTCUSDT"]


def test_carry_funding_signal_uses_only_already_published_rates():
    at = 30 * 24 * HOUR
    times = list(range((at - 7 * 24 * HOUR) * 1000, at * 1000 + 1, 8 * HOUR * 1000))
    rates = [{"rate": .001} for _ in times]
    changed = rates[:-1] + [{"rate": -1}]
    for history in (rates, changed):
        prefix = np.r_[0, np.cumsum([row["rate"] for row in history])]
        assert rebalance_signal(history, times, prefix, at, 100, 100, CarryRule(7, 14))


def test_carry_cancels_common_price_move_and_reconciles_four_fills():
    pair = "BTCUSDT"
    prices = [100, 100, 102, 105]
    bars = [{"time": i * HOUR, "open": price, "close": price, "low": price} for i, price in enumerate(prices)]
    events = [{"time_ms": i * HOUR * 1000, "rate": .005, "mark": price}
              for i, price in enumerate(prices)]
    result = simulate({pair: bars}, {pair: {"trades": bars, "funding": events,
                                           "marks": [{"close": p, "high": p} for p in prices]}},
                      None, 100_000)
    assert result["trades"] == 1 and result["funding_events"] == 2 and result["forced_closes"] == 0
    assert result["basis_cents"] == 0
    assert result["net_cents"] == result["funding_cents"] - result["fees_cents"] - result["friction_cents"]
    assert result["spot_net_cents"] > 0 > result["short_net_cents"]
    assert abs(result["net_cents"] - result["spot_net_cents"] - result["short_net_cents"]) <= 1


def test_basis_entry_waits_for_closed_premium_and_exits_after_convergence():
    pair = "BTCUSDT"
    spot = [{"time": i*HOUR, "open": 100., "close": 100., "low": 100.} for i in range(230)]
    futures = [{**bar, "open": 101.5 if 171 <= i <= 180 else 100.,
                "close": 101.5 if 170 <= i < 180 else 100.} for i, bar in enumerate(spot)]
    marks = [{"close": row["close"], "high": max(row["open"], row["close"])} for row in futures]
    funding = [{"time_ms": i*HOUR*1000, "rate": 0., "mark": 100.} for i in range(0, 230, 8)]
    result = simulate({pair: spot}, {pair: {"trades": futures, "marks": marks, "funding": funding}},
                      None, 100000, stress=True, basis_rule=BasisRule(48, 5))
    assert result["trades"] == 1
    assert result["basis_cents"] > result["fees_cents"]+result["friction_cents"]
    assert result["net_cents"] > 0


def test_portfolio_strategy_report_contract(tmp_path):
    with TestClient(create_app(tmp_path / "test.sqlite3"), base_url="http://localhost") as client:
        route = "/api/research/portfolio-strategies"
        assert client.get(route).json() == {"report": None}
        (tmp_path / "slow-trend.json").write_text('{"approved": false}', encoding="utf-8")
        (tmp_path / "carry-study.json").write_text('{"candidate": null}', encoding="utf-8")
        (tmp_path / "delivery-basis.json").write_text('{"approved": false}', encoding="utf-8")
        (tmp_path / "spot-vs-futures.json").write_text('{"status": "completed"}', encoding="utf-8")
        (tmp_path / "carry-combinations.json").write_text('{"weights": {}}', encoding="utf-8")
        assert client.get(route).json() == {"report": {"approved": False}}
        assert client.get(route + "?strategy=carry").json() == {"report": {"candidate": None}}
        assert client.get(route + "?strategy=delivery").json() == {"report": {"approved": False}}
        assert client.get(route + "?strategy=spot-futures").json() == {"report": {"status": "completed"}}
        assert client.get(route + "?strategy=carry-combinations").json() == {"report": {"weights": {}}}
        assert client.get(route + "?strategy=rotation-agents").json() == {"report": None}
        (tmp_path / "rotation-agents.json").write_text('{"agents": {"breadth": true}}', encoding="utf-8")
        assert client.get(route + "?strategy=rotation-agents").json() == {"report": {"agents": {"breadth": True}}}
        assert client.get(route + "?strategy=monthly-rotation").json() == {"report": None}
        (tmp_path / "monthly-rotation.json").write_text('{"monthly_variant": {}}', encoding="utf-8")
        assert client.get(route + "?strategy=monthly-rotation").json() == {"report": {"monthly_variant": {}}}
        assert client.get(route + "?strategy=five-percent").json() == {"report": None}
        (tmp_path / "five-percent-monthly.json").write_text('{"target_mean_pct": 5}', encoding="utf-8")
        assert client.get(route + "?strategy=five-percent").json() == {"report": {"target_mean_pct": 5}}
        assert client.get(route + "?strategy=intraday-evolution").json() == {"report": None}
        (tmp_path / "intraday-evolution.json").write_text('{"evolution_policy": {}}', encoding="utf-8")
        assert client.get(route + "?strategy=intraday-evolution").json() == {"report": {"evolution_policy": {}}}
        assert client.get(route + "?strategy=coordinator").json() == {"report": None}
        allocation = '{"primary_allocation":{"mode":"75_25_with_reserve"}}'
        (tmp_path / "primary-allocation.json").write_text(allocation, encoding="utf-8")
        assert client.get(route + "?strategy=coordinator").json() == {"report": None}
        (tmp_path / "coordinator-primary.json").write_text(
            '{"primary_allocation":{"mode":"coordinator_context_range_trend"}}', encoding="utf-8")
        assert client.get(route + "?strategy=coordinator").json() == {
            "report": {"primary_allocation": {"mode": "coordinator_context_range_trend"}}
        }
        assert client.get(route + "?strategy=other").status_code == 422


def test_dated_basis_decision_uses_prior_close_and_stressed_costs():
    spot = [{"time": i * HOUR, "open": 100, "close": 100} for i in range(26)]
    futures = [{**row, "volume": 500} for row in spot]
    expiry = 35 * 24 * HOUR
    futures[23]["close"] = 100.5
    assert choose_entry(spot, futures, expiry) is None
    futures[23]["close"] = 101.2
    entry, basis = choose_entry(spot, futures, expiry)
    assert entry == 24 and basis > 100
    futures[24]["open"] = 50
    futures[24]["close"] = 50
    assert choose_entry(spot, futures, expiry) == (entry, basis)


def test_day_objective_keeps_flat_sessions_visible_and_includes_exact_loss_limit():
    rows = [{"net_cents": value, "trades": int(value != 0)}
            for value in (1, 0, -SMALL_LOSS_CENTS, -SMALL_LOSS_CENTS - 1)]
    result = summarize(rows)
    assert tuple(result[key] for key in ("positive_days", "flat_days", "small_loss_days", "larger_loss_days")) == (1, 1, 1, 1)
    assert result["acceptable_day_rate"] == .75 and result["active_days"] == 3


def test_virtual_carry_rejects_weights_that_cannot_cover_both_legs():
    with pytest.raises(ValueError, match="total at most 50%"):
        simulate({"BTCUSDT": [], "ETHUSDT": []}, {}, None, 100_000,
                 allocations={"BTCUSDT": .30, "ETHUSDT": .25})
