from datetime import date, datetime, time, timezone
from gzip import compress
from io import BytesIO
from json import dumps

import numpy as np
from fastapi.testclient import TestClient

from lab.ensemble_research import book_asof, market_context, merge_votes
from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.market_day import Moscow, step_day
from lab.research_archive import read_depth_rows, read_minutes, write_depth, write_depth_day, write_minutes
from lab.research_data import COUNT, HORIZON, WARMUP, aggregate, prepare_day
from lab.walk_forward import folds, matched_random


DAY = date(2026, 1, 3)
PAIRS = ("BTCUSDT", "ETHUSDT")


def minutes(start, count):
    return [{"time": start + i * 60, "close_time": start + (i + 1) * 60, "open": 100.0,
             "high": 105.0, "low": 99.0, "close": 100 + (i % 7) * .1, "volume": 2.0, "closed": True}
            for i in range(count)]


def test_aggregation_discards_gaps_and_open_higher_timeframe():
    rows = minutes(0, 15)
    rows.pop(7)
    rows[-1]["closed"] = False
    result = aggregate(rows, 300)
    assert len(result) == 1
    assert result[0]["close_time"] == 300 and result[0]["volume"] == 10


def test_research_features_ignore_unclosed_timeframes_and_outcome_stays_in_day(monkeypatch):
    start = int(datetime.combine(DAY, time(), Moscow).timestamp())
    first = start - WARMUP * 300
    original = minutes(first, (WARMUP + COUNT) * 5)
    vote = {"up": 0, "down": 0, "strength": 0, "vote": "skip", "specialists": [{"vote": "skip"}] * 5}
    monkeypatch.setattr("lab.research_data.market_votes", lambda *_: vote)
    data = {pair: original for pair in PAIRS}
    costs = ExecutionCosts(10, 4, 3)
    before = prepare_day(DAY, data, {"source": "fixture"}, costs, 250_000)
    changed = [dict(bar) for bar in original]
    changed[(WARMUP + 1) * 5]["open"] = 110
    changed[(WARMUP + 1) * 5]["close"] = 111
    after = prepare_day(DAY, {**data, PAIRS[0]: changed}, {"source": "fixture"}, costs, 250_000)
    np.testing.assert_array_equal(before.features[0], after.features[0])
    assert before.entry_returns[0, 0] != after.entry_returns[0, 0]
    assert np.isnan(before.entry_returns[-HORIZON - 1:]).all()
    assert np.isfinite(before.entry_returns[-HORIZON - 2]).all()
    schedule = {(0, PAIRS[0]), (1, PAIRS[0]), (23, PAIRS[1])}
    draws = list(matched_random(before, schedule, 5))
    assert draws == list(matched_random(before, schedule, 5))
    assert all(len(draw) == len(schedule) and sum(pair == PAIRS[0] and cursor < 11 for cursor, pair in draw) == 2
               for draw in draws)


def test_costed_virtual_fills_move_price_and_reconcile_portfolio():
    pair = PAIRS[0]
    candles = aggregate(minutes(0, 20), 300)
    vote = {"up": 3, "down": 0, "strength": 0, "vote": "up", "specialists": []}
    report = []
    for spread, slippage in ((0, 0), (10, 5)):
        setup = {"warmup": 0, "count": 4, "interval": "5m", "horizon": 12, "fee_bps": 10,
                 "spread_bps": spread, "slippage_bps": slippage}
        state = {"cash": 100_000, "positions": {}, "orders": [], "fees": 0,
                 "peak_equity": 100_000, "max_drawdown_pct": 0.0}
        for cursor in range(4):
            state, _ = step_day({"setup": setup, "candles": {pair: candles}, "cursor": cursor, "state": state},
                                observed_votes={pair: vote})
        assert not state["positions"] and not state["orders"]
        report.append(state)
    buy, sell = report[1]["fills"]
    assert buy["price"] == 100.1 and sell["price"] == 99.9
    assert buy["at"] == 300 and sell["at"] == 900
    assert report[1]["cash"] == 100_000 + sell["result"] < report[0]["cash"]
    assert report[1]["friction"] == buy["friction"] + sell["friction"] > 0
    assert report[1]["max_drawdown_pct"] > 0


def test_walk_forward_holdout_is_disjoint_and_last():
    windows = list(folds(list(range(12)), 4, 2, 2, 2))
    assert windows[0] == ("walk_forward", [0, 1, 2, 3], [4, 5], [6, 7])
    assert windows[-1] == ("holdout", list(range(8)), [8, 9], [10, 11])
    assert all(max(train) < min(val) <= max(val) < min(test) for _, train, val, test in windows)


def test_parquet_round_trip_and_depth_api_as_of(tmp_path):
    archive = tmp_path / "research"
    payload = {pair: minutes(0, 5) for pair in PAIRS}
    provenance = {"source": "fixture", "pages": {}}
    write_minutes(archive, DAY, payload, provenance)
    assert read_minutes(archive, DAY, PAIRS) == (payload, provenance)
    now = 1_767_399_000_000
    data = {"source": "fixture", "pair": PAIRS[0], "bids": [[99.95, 10]], "asks": [[100.05, 8]]}
    write_depth(archive, {**data, "observed_ms": now - 1000})
    write_depth(archive, {**data, "observed_ms": now + 1000})
    with TestClient(create_app(tmp_path / "test.sqlite3"), base_url="http://localhost") as client:
        route = f"/api/research/depth/BTCUSDT?at_ms={now}"
        response = client.get(route)
        assert response.status_code == 200, response.text
        snapshot = response.json()["snapshot"]
        assert snapshot["age_ms"] == 1000 and snapshot["observed_ms"] == now - 1000
        assert np.isclose(snapshot["spread_bps"], 10)
        assert snapshot["bid_depth_10bps_usdt"] == 999.5
        assert client.get(route + "&max_age_ms=500").json()["snapshot"] is None


def test_daily_book_archive_and_features_use_as_of_observations(tmp_path):
    pair = PAIRS[0]
    stamp = int(datetime.combine(DAY, time(hour=1), timezone.utc).timestamp() * 1000)
    sample = {"source": "fixture", "pair": pair, "bids": [[99.95, 10]], "asks": [[100.05, 8]]}
    original = {**sample, "observed_ms": stamp - 1000}
    future = {**sample, "observed_ms": stamp + 1000, "bids": [[99.95, 20]]}
    write_depth_day(tmp_path, DAY, [original, future])
    write_depth_day(tmp_path, DAY, [original, future])
    write_depth(tmp_path, original)
    rows = read_depth_rows(tmp_path, pair, stamp - 10_000, stamp + 10_000)
    assert rows == [original, future]
    times = [row["observed_ms"] for row in rows]
    assert book_asof(rows, times, stamp) == book_asof(rows[:1], times[:1], stamp)
    assert book_asof(rows, times, stamp, max_age_ms=500) is None
    before = [{**row, "quote_volume": 100} for row in minutes(0, 15)]
    changed = before[:13] + [{**row, "close": 200, "quote_volume": 400} for row in before[13:]]
    np.testing.assert_array_equal(market_context({pair: before}, 12, pair), market_context({pair: changed}, 12, pair))


def test_ensemble_research_api_selects_the_local_report(tmp_path):
    with TestClient(create_app(tmp_path / "test.sqlite3"), base_url="http://localhost") as client:
        route = "/api/research/ensemble"
        assert client.get(route).json() == {"report": None}
        (tmp_path / "ensemble-upgrade.json").write_text(dumps({"approved": False}), encoding="utf-8")
        (tmp_path / "ensemble-book.json").write_text(dumps({"book": True}), encoding="utf-8")
        assert client.get(route).json() == {"report": {"approved": False}}
        assert client.get(route + "?dataset=book").json() == {"report": {"book": True}}
        assert client.get(route + "?dataset=other").status_code == 422


def test_correlated_votes_count_as_one_signed_feature():
    votes = np.array([[1., 1., 0.], [1., -1., 1.], [-1., -1., 0.]])
    np.testing.assert_array_equal(merge_votes(votes, (0, 1)), [[1, 0], [0, 1], [-1, 0]])
    np.testing.assert_array_equal(votes[:, 1], [1, -1, -1])


def test_tardis_import_rounds_availability_without_entering_the_next_utc_day(monkeypatch):
    from scripts import archive_depth

    start = int(datetime.combine(DAY, time(), timezone.utc).timestamp()) * 1_000_000
    levels = [f"{side}[{index}].{key}" for index in range(5) for side in ("bids", "asks")
              for key in ("price", "amount")]
    header = ",".join(["exchange", "symbol", "local_timestamp", *levels])
    local_times = [start + 1, start + 86_400_000_000 - 1]
    lines = [header, *(f"binance,BTCUSDT,{stamp},99.9,1,100.1,1" + "," * 16 for stamp in local_times)]
    monkeypatch.setattr(archive_depth, "urlopen", lambda *args, **kwargs: BytesIO(compress("\n".join(lines).encode())))
    rows = list(archive_depth.import_tardis(DAY, "BTCUSDT", 2))
    assert [row["observed_ms"] for row in rows] == [start // 1000 + 1]
