import gzip
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from lab.coordinator_replay import ARCHIVE_NAME
from lab.main import create_app
from lab.replay import simulate

START = 1_799_999_700
STEP = 60


def bars():
    return [
        {"time": START + i * STEP, "close_time": START + (i + 1) * STEP,
         "open": open_, "high": max(open_, close), "low": min(open_, close),
         "close": close, "volume": 12, "closed": True}
        for i, (open_, close) in enumerate([(10, 11), (12, 14), (13, 12), (11, 9), (8, 10), (10, 12)])
    ]


def portfolio(result, name):
    return next(item for item in result if item["id"] == name)


def test_execution_uses_delayed_open_and_applies_fee():
    config = {"delay_bars": 2, "fee_bps": 100}
    data = bars()
    before_fill = portfolio(simulate(config, data, 2), "hold")
    assert before_fill["cash"] == before_fill["equity"] == 1000
    result = portfolio(simulate(config, data, 3), "hold")
    fill, = result["fills"]
    assert fill["decision_at"] == data[0]["close_time"]
    assert fill["time"] == data[2]["time"]
    assert fill["price"] == data[2]["open"]
    assert fill["fee"] == pytest.approx(1000 / 1.01 * 0.01)
    assert result["equity"] == pytest.approx(1000 / 1.01 * 12 / 13)


def test_change_to_future_candles_cannot_change_existing_results():
    data = bars()
    config = {"delay_bars": 1, "fee_bps": 10}
    changed = data[:3] + [{**bar, "open": 900, "high": 1200, "close": 1000} for bar in data[3:]]
    for cursor in range(4):
        assert simulate(config, data, cursor) == simulate(config, changed, cursor)
    result = simulate(config, data, len(data))
    for item in result:
        assert item["cash"] >= 0
        assert all(fill["decision_at"] <= fill["time"] for fill in item["fills"])
    assert portfolio(result, "cash")["equity"] == 1000
    assert portfolio(result, "ensemble")["trade_count"] > 0


@pytest.fixture
def replay_client(monkeypatch, tmp_path):
    monkeypatch.setattr("lab.market.time", lambda: START + 5.5 * STEP)
    monkeypatch.setattr("lab.replay.time", lambda: START + 10 * STEP)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=[
            [bar["time"] * 1000, str(bar["open"]), str(bar["high"]), str(bar["low"]),
             str(bar["close"]), "12", bar["close_time"] * 1000 - 1]
            for bar in bars()
        ])

    def session():
        return TestClient(create_app(tmp_path / "replay.sqlite3", market_transport=httpx.MockTransport(respond)),
                          base_url="http://localhost")
    return session, requests


def create(client, **overrides):
    return client.post("/api/replays", json={
        "asset": "BTCUSDT", "interval": "1m", "start": START, "end": START + 6 * STEP, **overrides,
    })


def test_replay_snapshots_only_closed_requested_bars_and_preserves_state(replay_client):
    session, requests = replay_client
    with session() as client:
        response = create(client, start=START + STEP)
        assert response.status_code == 201
        payload = response.json()
        assert payload["experiment"]["count"] == 4
        assert payload["candles"] == []
        replay_id = payload["experiment"]["id"]
        route = f"/api/replays/{replay_id}"
        assert client.get(route + "/patterns?cursor=0").json()["items"] == []
        assert client.get(route + "/patterns?cursor=1").status_code == 409
        result = client.put(route + "/cursor", json={"cursor": 2, "revision": 0}).json()
        assert result["experiment"]["cursor"] == 2
        assert [bar["time"] for bar in result["candles"]] == [START + STEP, START + 2 * STEP]
        assert client.get(route + "/patterns?cursor=2").status_code == 200
        assert client.get(route + "/patterns?cursor=3").status_code == 409
        assert client.put(route + "/cursor", json={"cursor": 4, "revision": 0}).status_code == 409
        assert client.put(route + "/cursor", json={"cursor": 2, "revision": 0}).json() == result
        assert client.put(route + "/cursor", json={"cursor": 5, "revision": 1}).status_code == 422
    with session() as client:
        assert client.get(route).json() == result
        assert client.get("/api/replays").json()[0]["cursor"] == 2
        assert client.get(f"/api/replays?before={replay_id}").json() == []
        reset = client.put(route + "/cursor", json={"cursor": 0, "revision": 1}).json()
        assert reset["candles"] == []
        assert all(item["equity"] == 1000 and not item["history"] for item in reset["portfolios"])
        repeated = client.put(route + "/cursor", json={"cursor": 2, "revision": 2}).json()
        assert repeated["portfolios"] == result["portfolios"]
    assert len(requests) == 1


def test_replay_rejects_bad_period_and_missing_history(replay_client):
    session, requests = replay_client
    with session() as client:
        assert create(client, start=START + STEP, end=START).status_code == 422
        assert create(client, end=START + 11 * STEP).status_code == 422
        assert create(client, start=START - 1000 * STEP).status_code == 422
        assert create(client, delay_bars=0).status_code == 422
        assert requests == []
        assert create(client, end=START + STEP).status_code == 422
        assert client.get("/api/replays").json() == []


def test_coordinators_follow_visible_cursor_without_future_marks_or_fills(replay_client, tmp_path):
    session, _ = replay_client
    names = ("coordinator_75_25", "coordinator_60_40", "coordinator_hybrid", "coordinator_defensive",
             "coordinator_filtered_90h", "coordinator_filtered_trend", "coordinator_adaptive_short",
             "coordinator_range_filter", "coordinator_similar_trades", "coordinator_similar_trades_both",
             "coordinator_similar_trades_context", "coordinator_similar_trades_context_trend", "coordinator_context_range_trend")
    with gzip.open(tmp_path / ARCHIVE_NAME, "wt", encoding="utf-8") as handle:
        json.dump({"version": 1, "start": START-60, "end": START+3*STEP, "budget": 100,
                   "portfolios": {name: {
                       "points": [[START-60, 100, 25], [START+2*STEP, 95, 25], [START+3*STEP, 114, 100]],
                       "fills": [{"available_at": START+2*STEP, "time": START+STEP, "notional": 75, "fee": 0.1}],
                   } for name in names}}, handle)
    with session() as client:
        payload = create(client).json()
        assert payload["coordinator"]["status"] == "available"
        assert len(payload["portfolios"]) == 5 + len(names)
        route = f"/api/replays/{payload['experiment']['id']}/cursor"
        assert portfolio(payload["portfolios"], "coordinator_75_25")["cash"] == 250
        before = client.put(route, json={"cursor": 1, "revision": 0}).json()
        current = client.put(route, json={"cursor": 2, "revision": 1}).json()
        after = client.put(route, json={"cursor": 3, "revision": 2}).json()
        for name in names:
            initial = portfolio(before["portfolios"], name)
            marked = portfolio(current["portfolios"], name)
            later = portfolio(after["portfolios"], name)
            assert initial["equity"] == 1000 and not initial["fills"]
            assert marked["equity"] == 950 and marked["trade_count"] == 1
            assert marked["fees"] == 1 and marked["max_drawdown_percent"] == pytest.approx(5)
            assert later["equity"] == 1140 and later["history"][:2] == marked["history"]
        exhausted = client.put(route, json={"cursor": 4, "revision": 3}).json()
        assert exhausted["coordinator"]["status"] == "outside_archive"
        restored = client.put(route, json={"cursor": 2, "revision": 4}).json()
        assert restored["portfolios"] == current["portfolios"]
