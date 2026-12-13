import httpx
import pytest
from fastapi.testclient import TestClient

from lab.main import create_app


NOW = 1_800_000_030
SYMBOL = "BTCUSDT"


@pytest.fixture
def exchange(tmp_path, monkeypatch):
    state = {"now": NOW, "requests": [], "status": 200}
    monkeypatch.setattr("lab.market.time", lambda: state["now"])

    def respond(request):
        state["requests"].append(request)
        if state["status"] != 200:
            return httpx.Response(state["status"], json={"code": -1003}, headers={"Retry-After": "30"})
        if request.url.path.endswith("/exchangeInfo"):
            return httpx.Response(200, json={"symbols": [
                {"symbol": SYMBOL, "baseAsset": "BTC", "quoteAsset": "USDT",
                 "isSpotTradingAllowed": True, "status": "TRADING"},
                {"symbol": "BTCUSDC", "baseAsset": "BTC", "quoteAsset": "USDC",
                 "isSpotTradingAllowed": True, "status": "TRADING"},
            ]})
        if request.url.params["symbol"] != SYMBOL:
            return httpx.Response(400, json={"code": -1121})
        if request.url.path.endswith("/klines"):
            return httpx.Response(200, json=[
                [1_799_999_940_000, "10", "15", "9", "14", "125", 1_799_999_999_999],
                [1_800_000_000_000, "14", "16", "13", "15", "67", 1_800_000_059_999],
            ])
        return httpx.Response(200, json={
            "lastPrice": "15.25", "volume": "6437", "priceChangePercent": "-2.25",
            "closeTime": NOW * 1000,
        })

    def session():
        return TestClient(create_app(tmp_path / "market.sqlite3", market_transport=httpx.MockTransport(respond)),
                          base_url="http://localhost")

    return session, state


def test_catalog_quote_and_all_candle_intervals(exchange):
    session, state = exchange
    with session() as client:
        catalog = client.get("/api/market/assets").json()
        assert catalog["source"] == "binance-spot"
        assert [asset["id"] for asset in catalog["assets"]] == [SYMBOL]
        assert catalog["intervals"] == ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
        quote = client.get(f"/api/market/quote/{SYMBOL}").json()
        assert (quote["price"], quote["volume_24h"], quote["change_percent"], quote["as_of"]) == (15.25, 6437, -2.25, NOW)
        for interval in catalog["intervals"]:
            payload = client.get(f"/api/market/candles/{SYMBOL}?interval={interval}").json()
            assert payload["source"] == "binance-spot"
            assert state["requests"][-1].url.params["interval"] == interval
            assert [bar["closed"] for bar in payload["candles"]] == [True, False]
            assert payload["candles"][1]["volume"] == 67


def test_history_bounds_and_validation(exchange):
    session, state = exchange
    with session() as client:
        url = f"/api/market/candles/{SYMBOL}?start=1799999000&end=1800001000&limit=2"
        assert client.get(url).status_code == 200
        params = state["requests"][-1].url.params
        assert (params["startTime"], params["endTime"], params["limit"]) == ("1799999000000", "1800000999999", "2")
        for bad in ("?interval=2m", "?limit=1001", "?start=10&end=9"):
            assert client.get(f"/api/market/candles/{SYMBOL}" + bad).status_code == 422
        assert client.get("/api/market/quote/BTCUSD").status_code == 422
        assert client.get("/api/market/quote/NOTREALUSDT").status_code == 404
        assert len(state["requests"]) == 2


def test_cache_persists_and_falls_back_without_demodata(exchange):
    session, state = exchange
    url = f"/api/market/candles/{SYMBOL}?interval=1m"
    with session() as client:
        initial = client.get(url).json()
        assert not initial["stale"]
        assert client.get(url).json() == initial
        assert len(state["requests"]) == 1
    state.update(status=503, now=NOW + 90)
    with session() as client:
        cached = client.get(url).json()
        assert cached["stale"] and cached["age_seconds"] == 90
        assert cached["candles"] == initial["candles"]
        assert client.get(url).json() == cached
        assert len(state["requests"]) == 2
        assert client.get(f"/api/market/quote/{SYMBOL}").status_code == 503


def test_rate_limit_blocks_other_upstream_requests(exchange):
    session, state = exchange
    state["status"] = 429
    with session() as client:
        assert client.get("/api/market/assets").status_code == 503
        assert client.get(f"/api/market/quote/{SYMBOL}").status_code == 503
        assert len(state["requests"]) == 1
