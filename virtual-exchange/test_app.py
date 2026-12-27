import json

import app as service
import pytest
import urllib.error
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "DB_PATH", tmp_path / "test.sqlite3")
    service._ticker_cache.clear()

    def fake_binance(path, params=None):
        if path == "ticker/24hr":
            return {"lastPrice": "65000", "priceChangePercent": "1.2", "highPrice": "66000", "lowPrice": "64000", "volume": "1200"}
        if path == "klines":
            return [[i * 900000, "64000", "66000", "63000", "65000", "12"] for i in range(40)]
        if path == "depth":
            return {"bids": [["64999", "0.2"], ["64998", "0.1"]], "asks": [["65001", "0.15"], ["65002", "0.25"]]}
        raise AssertionError(path)

    monkeypatch.setattr(service, "binance_json", fake_binance)
    with TestClient(service.app) as test_client:
        yield test_client


def test_market_and_candles_contract(client):
    market = client.get("/api/v1/market/BTCUSDT").json()
    candles = client.get("/api/v1/market/BTCUSDT/candles?interval=15m&limit=40").json()
    assert market["price"] == 65000
    assert market["source"] == "binance-spot-public"
    assert candles["timezone"] == "UTC"
    assert len(candles["candles"]) == 40
    assert candles["candles"][0]["close"] == 65000
    depth = client.get("/api/v1/market/BTCUSDT/depth?limit=5").json()
    assert depth["source"] == "binance-spot-public"
    assert depth["bids"][0] == [64999, 0.2]
    assert depth["asks"][0] == [65001, 0.15]


def test_primary_strategy_reports_the_frozen_hybrid(client, tmp_path, monkeypatch):
    path = tmp_path / "coordinator-primary.json"
    monkeypatch.setattr(service, "PRIMARY_REPORT", path)
    assert client.get("/api/v1/strategies/primary").json() == {"strategy": None}
    path.write_text(json.dumps({
        "primary_allocation": {"mode": "coordinator_hybrid", "pairs": ["BTCUSDT", "ETHUSDT", "SOLUSDT"]},
        "coordinator_hybrid": {"full": {"months": 74, "compounded_pct": 337.59},
                               "years": {"2022": {"months": 12, "compounded_pct": 14.40}}},
    }), encoding="utf-8")
    strategy = client.get("/api/v1/strategies/primary").json()["strategy"]
    assert strategy["id"] == "coordinator_hybrid"
    assert strategy["full"]["compounded_pct"] == 337.59
    assert strategy["years"]["2022"]["compounded_pct"] == 14.40


def test_market_order_is_virtual_and_idempotent(client):
    payload = {"agent_id": "test-bot", "client_order_id": "entry-1", "symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": 0.001}
    first = client.post("/api/v1/orders", json=payload).json()
    second = client.post("/api/v1/orders", json=payload).json()
    account = client.get("/api/v1/account").json()
    assert first["order"]["status"] == "FILLED"
    assert first["order"]["avg_price"] == 65000
    assert second["duplicate"] is True
    assert account["real_orders_enabled"] is False
    assert account["balances"]["BTC"]["total"] == pytest.approx(0.001)
    assert account["balances"]["USDT"]["total"] == pytest.approx(9934.935)
    assert len(client.get("/api/v1/fills").json()["fills"]) == 1


def test_limit_order_reserves_then_cancel_releases_balance(client):
    opened = client.post("/api/v1/orders", json={"symbol": "BTCUSDT", "side": "BUY", "type": "LIMIT", "quantity": 0.1, "price": 60000}).json()["order"]
    before = client.get("/api/v1/account").json()
    canceled = client.delete(f"/api/v1/orders/{opened['id']}").json()["order"]
    after = client.get("/api/v1/account").json()
    assert opened["status"] == "OPEN"
    assert before["balances"]["USDT"]["reserved"] == pytest.approx(6006)
    assert before["free_usdt"] == pytest.approx(3994)
    assert canceled["status"] == "CANCELED"
    assert after["free_usdt"] == pytest.approx(10000)


def test_limit_buy_fills_at_better_crossing_price(client):
    order = client.post("/api/v1/orders", json={"symbol": "BTCUSDT", "side": "BUY", "type": "LIMIT", "quantity": 0.1, "price": 60000}).json()["order"]
    service.match_limits({"symbol": "BTCUSDT", "price": 59000, "source": "binance-spot-public"})
    filled = client.get("/api/v1/orders").json()["orders"][0]
    account = client.get("/api/v1/account").json()
    assert filled["id"] == order["id"]
    assert filled["status"] == "FILLED"
    assert filled["avg_price"] == 59000
    assert account["balances"]["USDT"]["reserved"] == 0
    assert account["free_usdt"] == pytest.approx(4094.1)


def test_order_book_fallback_is_explicitly_labeled_demo(client, monkeypatch):
    def offline(*_args, **_kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(service, "binance_json", offline)
    book = client.get("/api/v1/market/ETHUSDT/depth?limit=5").json()
    assert book["demo"] is True
    assert book["source"] == "demo-synthetic"
    assert len(book["bids"]) == len(book["asks"]) == 5


def test_rejects_spending_more_than_virtual_balance(client):
    response = client.post("/api/v1/orders", json={"symbol": "BTCUSDT", "side": "BUY", "quantity": 1})
    assert response.status_code == 400
    assert "Недостаточно" in response.json()["detail"]
