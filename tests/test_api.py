import pytest
from fastapi.testclient import TestClient

from lab.main import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "test.sqlite3"), base_url="http://localhost") as client:
        yield client


def test_health_and_loopback_host(client):
    assert client.get("/api/health").json() == {
        "status": "ok", "version": "0.7.0", "mode": "research", "phase": 7,
    }
    assert client.get("/api/health", headers={"Host": "example.com"}).status_code == 400


def test_demo_source_and_ohlcv(client):
    catalog = client.get("/api/demo/assets").json()
    assert catalog["source"] == "synthetic"
    for asset in catalog["assets"]:
        for interval in catalog["intervals"]:
            url = f"/api/demo/candles/{asset['id']}?interval={interval}&limit=7"
            payload = client.get(url).json()
            assert payload["source"] == "synthetic"
            assert payload == client.get(url).json()
            bars = payload["candles"]
            times = [bar["time"] for bar in bars]
            assert len(times) == 7
            assert times == sorted(set(times))
            for bar in bars:
                assert 0 < bar["low"] <= min(bar["open"], bar["close"])
                assert max(bar["open"], bar["close"]) <= bar["high"]
                assert bar["volume"] > 0


def test_demo_rejects_bad_requests(client):
    assert client.get("/api/demo/candles/BTC-USDT").status_code == 404
    assert client.get("/api/demo/candles/DEMO-B?interval=1m").status_code == 422
    assert client.get("/api/demo/candles/DEMO-B?limit=9999").status_code == 422


def test_demo_aggregates_one_price_path(client):
    base = client.get("/api/demo/candles/DEMO-B?interval=5m&limit=12").json()["candles"]
    hourly = client.get("/api/demo/candles/DEMO-B?interval=1h&limit=2").json()["candles"][-1]
    assert hourly == {
        "time": base[0]["time"], "open": base[0]["open"], "close": base[-1]["close"],
        "high": max(bar["high"] for bar in base), "low": min(bar["low"] for bar in base),
        "volume": sum(bar["volume"] for bar in base),
    }


def test_settings_and_log_survive_restart(tmp_path):
    db = tmp_path / "test.sqlite3"
    with TestClient(create_app(db), base_url="http://localhost") as client:
        assert client.get("/api/settings").json() == {"news_enabled": False}
        assert client.put("/api/settings", json={"news_enabled": "true"}).status_code == 422
        for _ in range(2):
            assert client.put("/api/settings", json={"news_enabled": True}).status_code == 200
    with TestClient(create_app(db), base_url="http://localhost") as client:
        assert client.get("/api/settings").json() == {"news_enabled": True}
        assert [event["kind"] for event in client.get("/api/events").json()] == ["settings", "system"]


def test_resources_tolerate_missing_gpu(client, monkeypatch):
    monkeypatch.setattr("lab.resources.shutil.which", lambda _: None)
    sample = client.get("/api/resources").json()
    assert 0 <= sample["cpu_percent"] <= 100
    assert 0 <= sample["ram_percent"] <= 100
    assert sample["ram_total_mib"] > 0
    assert sample["gpu"] is None
