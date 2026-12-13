from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from fastapi.testclient import TestClient

from lab.agent_store import AgentStore
from lab.main import create_app
from lab.store import Store


def fixture_replay(store):
    start = 1_767_225_600
    bars = [
        {"time": start + i * 60, "close_time": start + (i + 1) * 60, "open": 100 + i * 10,
         "high": 103 + i * 10, "low": 99 + i * 10, "close": 102 + i * 10, "volume": 10, "closed": True}
        for i in range(7)
    ]
    return store.create_replay({"source": "binance-spot", "asset": "BTCUSDT", "interval": "1m",
                                "start": start, "count": len(bars), "fee_bps": 100}, bars), bars


def test_agent_session_records_decision_before_next_open_and_survives_restart(tmp_path, monkeypatch):
    database = tmp_path / "lab.sqlite3"
    store = Store(database)
    store.initialize()
    replay_id, bars = fixture_replay(store)
    prefixes = []

    def assess(observed, interval, model=None):
        prefixes.append(len(observed))
        return {"at": observed[-1]["close_time"], "vote": "up" if len(observed) == 1 else "skip",
                "up": 2 if len(observed) == 1 else 0, "down": 0, "agents": []}

    monkeypatch.setattr("lab.main.assess", assess)
    with TestClient(create_app(database), base_url="http://localhost") as client:
        assert client.get("/api/agents/wallet").json() == {"balance": 0, "entries": []}
        credit = {"amount": 100_000, "request_id": str(uuid4())}
        for _ in range(2):
            assert client.post("/api/agents/wallet/credit", json=credit).json()["balance"] == credit["amount"]
        assert client.post("/api/agents/wallet/credit", json={**credit, "amount": 99}).status_code == 409
        assert client.post("/api/agents/session", json={"replay_id": replay_id, "model_id": 99}).status_code == 409
        session = client.post("/api/agents/session", json={"replay_id": replay_id}).json()
        assert client.post("/api/agents/session", json={"replay_id": replay_id}).status_code == 409
        route = f"/api/agents/session/{session['id']}/step"
        first = client.post(route, json={"cursor": 0}).json()
        assert first["decisions"][0]["order"] == "buy" and first["decisions"][0]["fill"] is None
        bought = client.post(route, json={"cursor": 1}).json()["decisions"][0]["fill"]
        assert bought["at"] == bars[1]["time"] and bought["signal_at"] == bars[0]["close_time"]
        assert bought["fee"] > 0 and bought["price"] == bars[1]["open"]
        assert client.post(route, json={"cursor": 1}).status_code == 409
    with TestClient(create_app(database), base_url="http://localhost") as client:
        assert client.get("/api/agents/session").json()["cursor"] == 2
        for cursor in range(2, 5):
            final = client.post(route, json={"cursor": cursor}).json()
        sold = final["decisions"][0]["fill"]
        assert sold["reason"] == "Истёк горизонт прогноза" and sold["price"] == bars[4]["open"]
        finished = client.post(route, json={"cursor": 5, "finish": True}).json()
        assert not finished["active"] and finished["decisions"][0]["close"] is None
        wallet = client.get("/api/agents/wallet").json()
        assert [row["kind"] for row in wallet["entries"]] == ["sell", "buy", "credit"]
        assert wallet["balance"] == 100_000 + bought["amount"] + sold["amount"]
    assert prefixes == [1, 2, 3, 4, 5]


def test_credit_is_atomic_under_concurrent_retry(tmp_path):
    store = Store(tmp_path / "lab.sqlite3")
    store.initialize()
    account = AgentStore(store)
    request_id = str(uuid4())
    with ThreadPoolExecutor(max_workers=4) as threads:
        list(threads.map(lambda _: account.credit(request_id, 100), range(12)))
    assert account.wallet()["balance"] == 100
    assert len(account.wallet()["entries"]) == 1
