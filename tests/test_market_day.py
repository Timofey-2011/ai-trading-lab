from datetime import datetime
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from lab import day_rl
from lab.main import create_app
from lab.day_exit import choose_exit, review_exits
from lab.day_patterns import exit_pattern_features, group_vote, pattern_ballots, review_pattern_votes
from lab.market_day import Moscow, WARMUP, market_votes, step_day


START = int(datetime(2025, 6, 12, tzinfo=Moscow).timestamp())
STEP = 300


def bars(start, count, factor=1):
    return [
        {"time": start + i * STEP, "close_time": start + (i + 1) * STEP, "open": (100 + i) * factor,
         "high": (104 + i) * factor, "low": (99 + i) * factor, "close": (102 + i) * factor,
         "closed": True, "volume": 10 + i % 20}
        for i in range(count)
    ]


def vote(up, down, strength):
    return {"up": up, "down": down, "strength": strength, "specialists": [],
            "vote": "up" if up >= 2 else "down" if down >= 2 else "skip"}


def test_day_ranks_pairs_sizes_budget_and_executes_on_next_open(monkeypatch):
    origins = []
    def inspect(observed, interval):
        origins.append(observed[-1]["close_time"])
        if observed[0]["open"] == 200:
            return vote(5, 0, .6) if len(observed) == 3 else vote(0, 3, .6)
        return vote(2, 0, .3)

    monkeypatch.setattr("lab.market_day.market_votes", inspect)
    timestamps = START - 2 * STEP
    data = {"BTCUSDT": bars(timestamps, 7), "ETHUSDT": bars(timestamps, 7, 2)}
    day = {"cursor": 0, "setup": {"warmup": 2, "count": 5, "interval": "5m", "horizon": 2, "fee_bps": 10},
           "candles": data, "state": {"cash": 100000, "fees": 0, "positions": {}, "orders": []}}
    state, event = step_day(day)
    assert not event["fills"]
    assert [(order["pair"], order["limit"]) for order in event["orders"]] == [("ETHUSDT", 30000), ("BTCUSDT", 10000)]
    assert origins == [START + STEP, START + STEP]
    changed = {**day, "candles": {key: value[:3] + [{**bar, "open": 900, "close": 1000} for bar in value[3:]]
                                 for key, value in data.items()}}
    assert step_day(changed) == (state, event)
    day["cursor"], day["state"] = 1, state
    state, event = step_day(day)
    assert [(fill["pair"], fill["at"], fill["price"]) for fill in event["fills"]] == [
        ("ETHUSDT", START + STEP, data["ETHUSDT"][3]["open"]),
        ("BTCUSDT", START + STEP, data["BTCUSDT"][3]["open"]),
    ]
    assert 60_000 <= state["cash"] < 100_000 and state["fees"] > 0
    assert event["orders"][0]["side"] == "sell" and event["orders"][0]["pair"] == "ETHUSDT"
    for cursor in range(2, 5):
        day["cursor"], day["state"] = cursor, state
        state, event = step_day(day)
    assert not state["positions"] and not state["orders"]


def test_market_specialists_are_finite_and_causal():
    data = bars(START, 60)
    result = market_votes(data[:49], "5m")
    assert len(result["specialists"]) == 5
    assert result["up"] + result["down"] <= 5


def test_scored_ensemble_ranks_pairs_by_net_estimate_with_fixed_allocation():
    pairs = ["BTCUSDT", "ETHUSDT"]
    day = {"cursor": 0, "setup": {"warmup": 2, "count": 5, "interval": "5m", "horizon": 2,
                                  "fee_bps": 10, "entry_allocation_pct": 20},
           "candles": {pair: bars(START, 7) for pair in pairs},
           "state": {"cash": 100_000, "fees": 0, "positions": {}, "orders": []}}
    observed = {"BTCUSDT": {**vote(5, 0, .6), "entry_score_bps": -10},
                "ETHUSDT": {**vote(1, 0, .3), "vote": "up", "entry_score_bps": 5}}
    _, event = step_day(day, observed_votes=observed)
    assert [(order["pair"], order["limit"]) for order in event["orders"]] == [
        ("ETHUSDT", 20_000), ("BTCUSDT", 20_000),
    ]


def test_exit_only_rl_learns_from_supported_paths_and_freezes_early_decision():
    from scripts.evaluate_ranked_exit_rl import Decision, MIN_SUPPORT, Trade, choose_exit, fit_exit_policy

    early = Decision((2, True, False, True), 20, 25)
    timer = Decision((1, False, False, True), -35, -50)
    trade = Trade(10_000, (early, timer))
    unsupported = fit_exit_policy([trade] * (MIN_SUPPORT - 1))
    assert choose_exit(trade, unsupported) == (1, -50)
    frozen = fit_exit_policy([trade] * MIN_SUPPORT)
    changed_future = Trade(10_000, (early, Decision((1, True, True, False), 90, 100)))
    assert choose_exit(trade, frozen) == choose_exit(changed_future, frozen) == (0, 25)


def test_ensemble_precision_labels_use_next_open_without_leaking_into_signals(monkeypatch):
    from scripts import evaluate_rl_ensemble_precision as precision

    pair = "BTCUSDT"
    pairs = [pair, "ETHUSDT"]
    setup = {"pairs": pairs, "warmup": 3, "count": 16, "interval": "5m", "horizon": 12,
             "exit_policy": "rl_flow"}
    candles = [{**bar, "quote_volume": 100, "taker_buy_quote_volume": 60} for bar in bars(START, 19)]

    def votes(observed, interval):
        return {**vote(3, 0, observed[-1]["close"]), "specialists": [{"vote": "up"}]}

    monkeypatch.setattr(precision, "PAIRS", pairs)
    monkeypatch.setattr(precision, "load_day", lambda *_: (dict(setup), {key: candles for key in pairs}))
    monkeypatch.setattr(precision, "market_votes", votes)

    before = precision.snapshot(None, datetime.fromtimestamp(START, Moscow).date())
    assert before.labels[0] == 1
    assert before.candidates[-1][0] == 2
    assert before.votes[3][pair]["vote"] == "skip"
    candles[16] = {**candles[16], "open": 90}
    after = precision.snapshot(None, datetime.fromtimestamp(START, Moscow).date())
    assert after.labels[0] == 0
    assert after.features[:2] == before.features[:2]
    assert after.votes[0] == before.votes[0]


def test_rl_meta_state_uses_only_the_estimates_of_eligible_entries():
    votes = {"BTCUSDT": vote(3, 0, .3), "ETHUSDT": vote(0, 3, .3)}
    legacy, actions = day_rl.observe(votes, {}, 10_000, 10_000, 0, 20, 3)
    votes["ETHUSDT"]["expected_net_bps"] = 100
    assert day_rl.observe(votes, {}, 10_000, 10_000, 0, 20, 3) == (legacy, actions)
    votes["BTCUSDT"]["expected_net_bps"] = -5
    assert day_rl.observe(votes, {}, 10_000, 10_000, 0, 20, 3) == (f"{legacy}:meta:-1", actions)
    votes["BTCUSDT"]["expected_net_bps"] = 12
    assert day_rl.observe(votes, {}, 10_000, 10_000, 0, 20, 3) == (f"{legacy}:meta:1", actions)
    votes["BTCUSDT"]["expected_net_band"] = 0
    votes["ETHUSDT"]["expected_net_band"] = 2
    assert day_rl.observe(votes, {}, 10_000, 10_000, 0, 20, 3) == (f"{legacy}:meta_rank:0", actions)


def test_rl_uses_next_closed_step_and_terminal_reward_without_future_prices(monkeypatch):
    pair = "BTCUSDT"
    monkeypatch.setattr("lab.market_day.market_votes", lambda *_: vote(3, 0, .3))
    data = bars(START, 8)
    setup = {"warmup": 2, "count": 6, "interval": "5m", "horizon": 6, "fee_bps": 10,
             "budget": 100_000, "day": "2025-06-12", "exit_policy": "rl"}
    day = {"cursor": 0, "setup": setup, "candles": {pair: data},
           "state": {"cash": setup["budget"], "positions": {}, "orders": [], "fees": 0}}
    # Give the first visit a deterministic entry so the test observes a fill.
    monkeypatch.setattr(day_rl, "EPSILON", 0)
    rewards = []
    for cursor in range(setup["count"]):
        day["cursor"] = cursor
        state, event = step_day(day)
        end = setup["warmup"] + cursor + 1
        changed = {**day, "candles": {pair: data[:end] + [
            {**bar, "open": 900, "close": 1000} for bar in data[end:]
        ]}}
        assert step_day(changed) == (state, event)
        assert state["rl"]["updates"] == cursor
        if cursor == 0:
            assert event["rl"]["reward_bps"] is None
            assert not event["fills"] and event["orders"][0]["side"] == "buy"
        else:
            rewards.append(event["rl"]["reward_bps"])
        if cursor == 1:
            assert event["fills"][0]["price"] == data[3]["open"]
            key = day["state"]["rl"]["pending"]["key"]
            assert state["rl"]["q"][key]["ensemble"] == day_rl.ALPHA * rewards[-1]
        day["state"] = state
    assert event["rl"]["action"] is None and state["rl"]["pending"] is None
    assert event["fills"][0]["reason"] == "Конец торгового дня"
    assert not state["positions"] and not state["orders"]
    assert abs(sum(rewards) - 10_000 * (state["cash"] - setup["budget"]) / setup["budget"]) < 1e-8


def test_rl_flow_confirms_down_from_closed_bars_and_preserves_timer():
    pair = "BTCUSDT"
    data = [{**bar, "quote_volume": 100, "taker_buy_quote_volume": 50} for bar in bars(START, 17)]
    setup = {"warmup": 3, "count": 14, "interval": "5m", "horizon": 12, "fee_bps": 10,
             "budget": 100_000, "day": "2025-06-12", "exit_policy": "rl_flow_frozen"}
    day = {"cursor": 0, "setup": setup, "candles": {pair: data},
           "state": {"cash": 99_000, "positions": {pair: {"units": "1000", "cost": 1000, "expires": 10}},
                     "orders": [], "fees": 0}}
    observed = {pair: vote(0, 3, .3)}
    state, event = step_day(day, observed_votes=observed)
    assert event["votes"][pair]["taker_sell_share"] == .5
    assert not event["orders"]
    strong = [{**bar, "taker_buy_quote_volume": 42.5} for bar in data]
    future = {**day, "candles": {pair: data[:4] + strong[4:]}}
    assert step_day(future, observed_votes=observed) == (state, event)
    _, confirmed = step_day({**day, "candles": {pair: strong}}, observed_votes=observed)
    assert confirmed["votes"][pair]["taker_sell_share"] == .575
    assert confirmed["orders"][0]["reason"] == "Сигнал вниз подтверждён потоком продаж"
    _, expired = step_day({**day, "cursor": 10}, observed_votes=observed)
    assert expired["orders"][0]["reason"] == "Истёк горизонт позиции"


@pytest.mark.parametrize("policy,frozen_policy", [("rl", "rl_frozen"), ("rl_flow", "rl_flow_frozen")])
def test_rl_day_api_resumes_training_and_freezes_earlier_checkpoint(tmp_path, monkeypatch, policy, frozen_policy):
    def snapshot(_, config):
        count = 6
        setup = {
            "request": config.model_dump(mode="json", exclude={"request_id"}, exclude_none=True),
            "day": config.day.isoformat(), "budget": config.budget, "interval": config.interval,
            "pairs": config.pairs, "count": count, "warmup": 2, "fee_bps": 10, "horizon": 6,
            "exit_policy": config.exit_policy,
        }
        candles = [{**bar, "quote_volume": 100, "taker_buy_quote_volume": 50}
                   for bar in bars(START, count + setup["warmup"])]
        return setup, {pair: candles for pair in config.pairs}

    monkeypatch.setattr("lab.main.load_day", snapshot)
    monkeypatch.setattr("lab.market_day.market_votes", lambda *_: vote(3, 0, .3))
    monkeypatch.setattr(day_rl, "EPSILON", 0)

    def session():
        return TestClient(create_app(tmp_path / "rl.sqlite3", serve_ui=False), base_url="http://localhost")

    def move(client, view, cursor):
        result = client.post(f"/api/market-days/{view['id']}/step", json={"cursor": cursor, "pair": "BTCUSDT"})
        return result

    body = {"day": "2025-06-12", "budget": 100_000, "pairs": ["BTCUSDT", "ETHUSDT"],
            "exit_policy": policy, "request_id": str(uuid4())}
    with session() as client:
        train = client.post("/api/market-days", json=body).json()
        train = move(client, train, 0).json()
        assert train["state"]["rl_stats"]["day_updates"] == 0
        assert "rl" not in train["state"]
        frozen = {**body, "day": "2025-06-14", "exit_policy": frozen_policy, "request_id": str(uuid4())}
        assert client.post("/api/market-days", json=frozen).status_code == 422
        frozen["rl_source_id"] = train["id"]
        assert client.post("/api/market-days", json=frozen).status_code == 422
        assert client.post(f"/api/market-days/{train['id']}/repeat",
                           json={"request_id": str(uuid4())}).status_code == 422
    with session() as client:
        assert client.post("/api/market-days", json=body).json() == train
        assert move(client, train, 0).status_code == 409
        for cursor in range(1, train["setup"]["count"]):
            train = move(client, train, cursor).json()
        stats = train["state"]["rl_stats"]
        assert stats["updates"] == stats["day_updates"] == 5
        assert client.post("/api/market-days", json={**frozen, "day": body["day"]}).status_code == 422
        assert client.post("/api/market-days", json={**frozen, "interval": "15m"}).status_code == 422
        assert client.post("/api/market-days", json={**frozen, "pairs": ["BTCUSDT", "SOLUSDT"]}).status_code == 422
        other_policy = "rl_flow_frozen" if policy == "rl" else "rl_frozen"
        assert client.post("/api/market-days", json={**frozen, "exit_policy": other_policy}).status_code == 422
        result = client.post("/api/market-days", json=frozen)
        assert result.status_code == 201, result.text
        view = result.json()
        for cursor in range(view["setup"]["count"]):
            view = move(client, view, cursor).json()
            assert not view["events"][0]["rl"]["explored"]
        assert view["state"]["rl_stats"] == {**stats, "day_updates": 0}
        continued = client.post("/api/market-days", json={
            **frozen, "exit_policy": policy, "request_id": str(uuid4()),
        }).json()
        continued = move(client, continued, 0).json()
        continued = move(client, continued, 1).json()
        assert continued["state"]["rl_stats"]["updates"] == 6
        assert continued["state"]["rl_stats"]["day_updates"] == 1
        assert client.get(f"/api/market-days/{train['id']}").json()["state"]["rl_stats"] == stats

        # A repeat uses the same archived candles and starts a fresh portfolio.
        monkeypatch.setattr("lab.main.load_day", lambda *_: pytest.fail("Repeat fetched market candles"))
        route = f"/api/market-days/{train['id']}/repeat"
        request = {"request_id": str(uuid4())}
        response = client.post(route, json=request)
        assert response.status_code == 201, response.text
        repeat = response.json()
        assert client.post(route, json=request).json() == repeat
        assert repeat["cursor"] == 0 and not repeat["bars"] and not repeat["state"]["fills"]
        assert repeat["setup"]["rl_source_id"] == train["id"]
        assert repeat["setup"]["rl_pass"] == 2
        assert repeat["setup"]["rl_previous_net"] == train["state"]["equity"] - body["budget"]
        assert repeat["state"]["rl_stats"] == {**stats, "day_updates": 0}
        for cursor in range(repeat["setup"]["count"]):
            repeat = move(client, repeat, cursor).json()
        assert repeat["bars"] == train["bars"]
        assert repeat["state"]["rl_stats"]["updates"] == 10
        third = client.post(f"/api/market-days/{repeat['id']}/repeat",
                            json={"request_id": str(uuid4())}).json()
        assert third["setup"]["rl_pass"] == 3 and third["state"]["rl_stats"]["updates"] == 10


def test_research_replay_matches_regular_step_with_causal_vote_snapshot():
    pair = "BTCUSDT"
    setup = {"warmup": WARMUP, "count": 10, "interval": "5m", "horizon": 6, "fee_bps": 10}
    data = bars(START, WARMUP + setup["count"])
    day = {"cursor": 0, "setup": setup, "candles": {pair: data},
           "state": {"cash": 100000, "fees": 0, "positions": {}, "orders": []}}
    for cursor in range(setup["count"]):
        day["cursor"] = cursor
        prefix = data[:WARMUP + cursor + 1]
        votes = {pair: market_votes(prefix, setup["interval"])}
        result = step_day(day)
        assert step_day(day, observed_votes=votes) == result
        day["state"] = result[0]


def test_strict_ensemble_filters_weak_signals_but_keeps_timer(monkeypatch):
    pair = "BTCUSDT"
    setup = {"warmup": 2, "count": 10, "interval": "5m", "horizon": 2, "fee_bps": 10}
    day = {"cursor": 2, "setup": setup, "candles": {pair: bars(START, 12)},
           "state": {"cash": 100000, "fees": 0, "positions": {}, "orders": []}}
    monkeypatch.setattr("lab.market_day.market_votes", lambda *_: vote(2, 0, .3))
    assert step_day({**day, "setup": {**setup, "exit_policy": "ensemble"}})[1]["orders"][0]["signal_margin"] == 2
    day["setup"] = {**setup, "exit_policy": "ensemble_strict"}
    _, event = step_day(day)
    assert not event["orders"] and event["votes"][pair]["withheld"] == "up"
    monkeypatch.setattr("lab.market_day.market_votes", lambda *_: vote(3, 0, .3))
    assert step_day(day)[1]["orders"][0]["signal_margin"] == 3

    day["state"]["positions"] = {pair: {"units": "10", "cost": 1000, "expires": 2}}
    monkeypatch.setattr("lab.market_day.market_votes", lambda *_: vote(0, 2, .3))
    _, event = step_day(day)
    assert event["votes"][pair]["withheld"] == "down"
    assert event["orders"][0]["side"] == "sell" and "signal_margin" not in event["orders"][0]


def test_exit_agent_learns_once_from_completed_error():
    example = {"pair": "BTCUSDT", "decision_at": START, "due": 4, "sell": True,
               "features": [1.0, 0.9, 0.0, 0.0, 0.0]}
    requested = []

    def proceeds(_, cursor):
        requested.append(cursor)
        return {1: 100, 4: 125}[cursor]

    assert choose_exit(example["features"], [], True)
    learning, reviews = review_exits({"pending": [example]}, 3, proceeds, train=True)
    assert not reviews and not requested and learning["pending"] == [example]
    learning, reviews = review_exits(learning, 4, proceeds, train=True)
    assert requested == [1, 4] and reviews[0]["correct"] is False
    assert learning["stats"]["wrong"] == learning["stats"]["updates"] == 1
    assert not choose_exit(example["features"], learning["weights"], True)
    assert review_exits(learning, 5, proceeds, train=True) == (learning, [])


def test_exit_confidence_threshold_and_override_scoring():
    features = [1.0]
    assert not choose_exit(features, [-0.20], True)
    assert choose_exit(features, [-0.20], True, cautious=True)
    assert not choose_exit(features, [-0.50], True, cautious=True)
    example = {"pair": "BTCUSDT", "decision_at": START, "due": 4,
               "sell": False, "features": features, "override": True}
    learning, _ = review_exits({"pending": [example]}, 4, lambda _, cursor: cursor, train=False)
    assert learning["stats"]["overrides"] == learning["stats"]["override_correct"] == 1
    assert learning["stats"]["updates"] == 0 and not learning["weights"]


def test_pattern_weights_only_use_matured_outcomes_and_group_similar_hits():
    engulfing = {"id": "one", "kind": "engulfing", "category": "candle", "direction": "down", "age": 0}
    hammer = {"id": "two", "kind": "hammer", "category": "candle", "direction": "up", "age": 1}
    old_engulfing = {**engulfing, "id": "old", "age": 2}
    unweighted = pattern_ballots([old_engulfing, engulfing, hammer], {})
    assert [item["id"] for item in unweighted] == ["one", "two"]
    assert group_vote(unweighted, "candle") == "skip"
    assert sum(abs(value) for value in exit_pattern_features(unweighted)) <= 1

    pending = [{**engulfing, "pair": "BTCUSDT", "due": index} for index in (4, 5)]
    calls = []

    def opening(pair, index):
        calls.append((pair, index))
        return 10 - index

    previous = {"pending": pending, "results": {}}
    assert review_pattern_votes(previous, 3, opening) == previous
    assert not calls
    reviewed = review_pattern_votes(previous, 5, opening)
    assert calls == [("BTCUSDT", 1), ("BTCUSDT", 4), ("BTCUSDT", 2), ("BTCUSDT", 5)]
    assert reviewed == {"pending": [], "results": {"engulfing": [2, 2]}}
    weighted = pattern_ballots([engulfing, hammer], reviewed["results"])
    assert group_vote(weighted, "candle") == "skip"
    assert weighted[0]["weight"] > weighted[1]["weight"]
    assert group_vote(pattern_ballots([engulfing, hammer], {"engulfing": [9, 10]}), "candle") == "down"


def test_day_snapshot_api_persists_cursor_and_hides_future(tmp_path):
    history = bars(START - WARMUP * STEP, WARMUP + 288)
    requests = []

    def market(request):
        requests.append(request)
        rows = history if request.url.params["symbol"] != "SOLUSDT" else history[:-1]
        return httpx.Response(200, json=[
            [bar["time"] * 1000, str(bar["open"]), str(bar["high"]), str(bar["low"]),
             str(bar["close"]), str(bar["volume"]), bar["close_time"] * 1000 - 1] for bar in rows
        ])

    def session():
        return TestClient(create_app(tmp_path / "days.sqlite3", market_transport=httpx.MockTransport(market)),
                          base_url="http://localhost")

    body = {"day": "2025-06-12", "budget": 12345, "pairs": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
            "request_id": str(uuid4())}
    with session() as client:
        response = client.post("/api/market-days", json=body)
        assert response.status_code == 201, response.text
        view = response.json()
        assert view["state"]["cash"] == 12345 and view["setup"]["start"] == START and view["bars"] == []
        assert view["setup"]["pairs"] == ["BTCUSDT", "ETHUSDT"] and "SOLUSDT" in view["setup"]["excluded"]
        route = f"/api/market-days/{view['id']}"
        assert client.post("/api/market-days", json=body).json()["id"] == view["id"]
        assert client.post("/api/market-days", json={**body, "budget": 22222}).status_code == 409
        assert client.post("/api/market-days", json={**body, "exit_policy": "other"}).status_code == 422
        assert client.post("/api/market-days", json={**body, "exit_policy": "adaptive"}).status_code == 409
        payload = client.post(route + "/step", json={"cursor": 0, "pair": "ETHUSDT"}).json()
        assert payload["cursor"] == 1 and len(payload["bars"]) == 1 and payload["bars"][0]["time"] == START
        assert client.post(route + "/step", json={"cursor": 0, "pair": "ETHUSDT"}).status_code == 409
    with session() as client:
        assert client.get(route + "?pair=ETHUSDT").json() == payload
        assert client.get("/api/agents/wallet").json()["balance"] == 0
    assert len(requests) == 3


def test_exit_review_uses_only_openings_already_replayed(monkeypatch):
    monkeypatch.setattr("lab.market_day.market_votes", lambda *_: vote(2, 0, .3))
    data = {"BTCUSDT": bars(START, 12)}
    setup = {"warmup": 2, "count": 10, "interval": "5m", "horizon": 2, "fee_bps": 10,
             "exit_policy": "adaptive"}
    day = {"cursor": 0, "setup": setup, "candles": data,
           "state": {"cash": 100000, "fees": 0, "positions": {}, "orders": []}}
    for cursor in range(10):
        day["cursor"] = cursor
        changed = {**day, "candles": {
            "BTCUSDT": [bar if n <= setup["warmup"] + cursor else {**bar, "open": 900, "close": 1000}
                        for n, bar in enumerate(data["BTCUSDT"])]
        }}
        day["state"], event = step_day(day)
        assert step_day(changed) == (day["state"], event)
        if cursor < 5:
            assert not event["exit_reviews"]
    assert day["state"]["exit_learning"]["stats"]["updates"] > 0
    assert not day["state"]["exit_learning"]["pending"]
    assert not day["state"]["positions"]
