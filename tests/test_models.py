import sqlite3
from json import loads
from threading import Event
from time import monotonic, sleep

import httpx
import numpy as np
from fastapi.testclient import TestClient

from lab.main import create_app
from lab.agents import predict
from lab.model_data import build_samples, split_samples

START = 1_767_225_600
STEP = 60


def fixture_bars(count=330):
    rng = np.random.default_rng(515)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, .003, count)))
    opens = [100, *closes[:-1]]
    return [
        {"time": START + i * STEP, "close_time": START + (i + 1) * STEP, "open": float(open_),
         "high": max(open_, close) * 1.001, "low": min(open_, close) * .999,
         "close": float(close), "volume": 5 + i % 27, "closed": True}
        for i, (open_, close) in enumerate(zip(opens, closes, strict=True))
    ]


def test_features_match_historical_prefix_and_split_purges_labels():
    bars = fixture_bars()
    full = build_samples(bars, STEP, horizon=5)
    prefix = build_samples(bars[:190], STEP, horizon=5)
    for array in ("basic", "with_patterns", "with_indicators", "sequences", "target", "decision_at"):
        assert np.array_equal(getattr(full, array)[:len(prefix.target)], getattr(prefix, array))
    split = split_samples(full)
    assert full.outcome_at[split["train"]].max() < full.decision_at[split["validation"]].min()
    assert full.outcome_at[split["validation"]].max() < full.decision_at[split["test"]].min()


def test_samples_never_span_a_gap_or_use_an_unclosed_bar():
    bars = fixture_bars()
    bars[52]["closed"] = False
    data = build_samples(bars, STEP, 3)
    before_gap = START + 52 * STEP
    after_gap = START + (53 + 24 + 12) * STEP
    assert all(time <= before_gap or time >= after_gap for time in data.decision_at)
    assert all(outcome <= before_gap for decision, outcome in zip(data.decision_at, data.outcome_at, strict=True)
               if decision <= before_gap)


def session(path):
    encoded = [[bar["time"] * 1000, str(bar["open"]), str(bar["high"]), str(bar["low"]),
                str(bar["close"]), str(bar["volume"]), bar["close_time"] * 1000 - 1] for bar in fixture_bars()]
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=encoded))
    return TestClient(create_app(path, market_transport=transport), base_url="http://localhost")


def start(client):
    response = client.post("/api/model-runs", json={
        "asset": "BTCUSDT", "interval": "1m", "start": START, "end": START + 330 * STEP, "device": "cpu",
    })
    assert response.status_code == 202
    return f"/api/model-runs/{response.json()['id']}"


def wait_result(client, route):
    until = monotonic() + 40
    while monotonic() < until:
        result = client.get(route).json()
        if result["status"] != "running":
            return result
        sleep(.05)
    raise AssertionError("Training did not finish")


def test_training_runs_real_estimators_and_persists_checkpoint(tmp_path):
    database = tmp_path / "models.sqlite3"
    with session(database) as client:
        route = start(client)
        run = wait_result(client, route)
        assert run["status"] == "completed", run["error"]
        report = run["result"]
        assert set(report["models"]) == {"majority", "momentum", "logistic", "xgb_basic", "xgb_patterns", "xgb_indicators", "cnn"}
        assert report["indicator_delta"] == report["models"]["xgb_indicators"]["accuracy"] - report["models"]["xgb_patterns"]["accuracy"]
        row = report["models"]["xgb_indicators"]
        assert row["growth_hits"] <= row["growth_calls"] <= report["partitions"]["test"]["count"]
        if row["growth_calls"]:
            assert row["growth_precision"] == row["growth_hits"] / row["growth_calls"]
        assert report["models"]["cnn"]["device"] == "cpu"
        assert report["pattern_delta"] == report["models"]["xgb_patterns"]["accuracy"] - report["models"]["xgb_basic"]["accuracy"]
    with session(database) as client:
        assert client.get(route).json() == run
        assert client.get("/api/model-runs").json()[0]["status"] == "completed"
    with sqlite3.connect(database) as db:
        dataset, artifacts = db.execute("SELECT dataset, artifacts FROM model_runs").fetchone()
        assert '"candles"' in dataset and '"booster"' in artifacts and '"weights"' in artifacts
        saved = loads(artifacts)
        samples = build_samples(loads(dataset)["candles"], STEP, 3)
        test = split_samples(samples)["test"][0]
        logistic, cnn = predict(saved["cnn"]["model"], samples.basic[test], samples.sequences[test], saved)
        assert np.isclose(logistic, saved["logistic"]["scores"][0])
        assert np.isclose(cnn, saved["cnn"]["scores"][0])


def test_training_can_cancel_and_keep_checkpoint(tmp_path, monkeypatch):
    ready = Event()
    release = Event()

    def fake_fit(samples, split, device, stage, checkpoint, check):
        stage("logistic")
        checkpoint("majority", {"accuracy": .5}, {"test": True})
        ready.set()
        release.wait(timeout=10)
        check()
        raise AssertionError("Expected stop")

    monkeypatch.setattr("lab.training.run_models", fake_fit)
    with session(tmp_path / "cancel.sqlite3") as client:
        route = start(client)
        try:
            assert ready.wait(timeout=10)
            another = client.post("/api/model-runs", json=client.get(route).json()["config"])
            assert another.status_code == 409
            assert client.post(route + "/cancel").json() == {"cancel_requested": True}
        finally:
            release.set()
        run = wait_result(client, route)
        assert run["status"] == "cancelled"
        assert run["result"]["models"] == {"majority": {"accuracy": .5}}


def test_sentiment_requires_permission_and_does_not_store_text(tmp_path, monkeypatch):
    database = tmp_path / "sentiment.sqlite3"
    seen = []

    def classify(config, directory):
        seen.append((config.text, config.download, directory))
        return {"source": "ProsusAI/finbert", "scores": [{"label": "neutral", "score": 1}]}

    monkeypatch.setattr("lab.training.classify_text", classify)
    text = "Sales increased over the quarter."
    with session(database) as client:
        assert client.post("/api/sentiment", json={"text": text}).status_code == 409
        client.put("/api/settings", json={"news_enabled": True})
        assert client.post("/api/sentiment", json={"text": text}).status_code == 200
        assert text not in client.get("/api/events").text
    assert seen == [(text, False, tmp_path / "finbert-cache")]
