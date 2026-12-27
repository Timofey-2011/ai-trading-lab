from contextlib import asynccontextmanager
from json import loads
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import httpx
from fastapi import FastAPI, HTTPException, Path as PathParam, Query, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import day_rl, demo
from .agent_store import AgentConflict, AgentStore
from .agents import advance_state, assess, model_for
from .coordinator_replay import ARCHIVE_NAME
from .day_store import DayStore
from .execution import ExecutionCosts
from .market import BASE_URL, INTERVALS, SYMBOL, Interval, Market, MarketUnavailable, UnknownMarketAsset
from .market_day import DayRepeat, DayStart, DayStep, day_view, load_day, step_day
from .patterns import analyze_patterns
from .replay import ReplayConfig, ReplayCursor, ReplayError, load_history, replay_view
from .research_archive import read_depth
from .resources import resources
from .sentiment import SentimentConfig, SentimentUnavailable
from .store import Store
from .training import TrainingConfig, TrainingWorker, WorkerBusy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.7.0"
MarketAsset = Annotated[str, PathParam(min_length=5, max_length=28)]
UnixTime = Annotated[int | None, Query(ge=0, le=4102444800)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    news_enabled: StrictBool


LocalId = Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)]


class Credit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount: Annotated[int, Field(strict=True, ge=1, le=100_000_000_00)]
    request_id: UUID


class AgentStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    replay_id: LocalId
    model_id: LocalId | None = None


class AgentStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cursor: Annotated[int, Field(strict=True, ge=0, le=1000)]
    finish: StrictBool = False


def create_app(database: Path = ROOT / ".local" / "lab.sqlite3", *, serve_ui: bool = True,
               market_transport: httpx.BaseTransport | None = None):
    store = Store(database)
    agent_store = AgentStore(store)
    days = DayStore(store)
    coordinator_archive = database.with_name(ARCHIVE_NAME)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.initialize()
        with httpx.Client(base_url=BASE_URL, timeout=httpx.Timeout(5, connect=3),
                          limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
                          transport=market_transport) as client:
            app.state.market = Market(store, client)
            app.state.training = TrainingWorker(store, app.state.market)
            try:
                yield
            finally:
                app.state.training.close()

    app = FastAPI(title="AI Trading Lab", version=VERSION, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": VERSION, "mode": "research", "phase": 7}

    @app.exception_handler(AgentConflict)
    async def agent_conflict(_: Request, error: AgentConflict):
        return JSONResponse({"detail": str(error)}, status_code=409)

    def require_day(day_id):
        stored = days.load(day_id)
        if not stored:
            raise HTTPException(404, "Торговый день не найден.")
        return stored

    @app.get("/api/market-days")
    def list_market_days():
        return days.list()

    @app.get("/api/research/depth/{pair}")
    def research_depth(pair: MarketAsset, at_ms: Annotated[int, Query(ge=1_000_000_000_000, le=4_102_444_800_000)],
                       max_age_ms: Annotated[int, Query(ge=0, le=3_600_000)] = 60_000):
        if pair != pair.upper() or not SYMBOL.fullmatch(pair):
            raise ReplayError("Укажите спотовую пару с USDT.")
        return {"pair": pair, "at_ms": at_ms, "snapshot": read_depth(database.parent / "research", pair, at_ms, max_age_ms)}

    @app.get("/api/research/walk-forward")
    def research_walk_forward(model: Literal["logistic", "lightgbm"] = "logistic"):
        filename = "walk-forward.json" if model == "logistic" else "walk-forward-lightgbm.json"
        try:
            data = (database.parent / filename).read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"report": None}
        return {"report": loads(data)}

    @app.get("/api/research/ensemble")
    def research_ensemble(dataset: Literal["candles", "book"] = "candles"):
        filename = "ensemble-book.json" if dataset == "book" else "ensemble-upgrade.json"
        try:
            data = (database.parent / filename).read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"report": None}
        return {"report": loads(data)}

    @app.get("/api/research/portfolio-strategies")
    def research_portfolio_strategy(
        strategy: Literal["trend", "carry", "carry-extended", "delivery", "spot-futures", "carry-combinations",
                          "rotation-agents", "monthly-rotation", "five-percent", "intraday-evolution",
                          "coordinator"] = "trend",
    ):
        filename = {"trend": "slow-trend.json", "carry": "carry-study.json", "carry-extended": "carry-extended.json",
                    "delivery": "delivery-basis.json", "spot-futures": "spot-vs-futures.json",
                    "carry-combinations": "carry-combinations.json", "rotation-agents": "rotation-agents.json",
                    "monthly-rotation": "monthly-rotation.json", "five-percent": "five-percent-monthly.json",
                    "intraday-evolution": "intraday-evolution.json", "coordinator": "coordinator-primary.json"}[strategy]
        try:
            data = (database.parent / filename).read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"report": None}
        return {"report": loads(data)}

    @app.post("/api/market-days", status_code=201)
    def start_market_day(config: DayStart):
        request = config.model_dump(mode="json", exclude={"request_id"}, exclude_none=True)
        request_id = str(config.request_id)
        day_id = days.duplicate(request_id, request)
        if day_id is None:
            checkpoint = None
            if config.rl_source_id is not None:
                source = require_day(config.rl_source_id)
                previous = source["setup"]
                checkpoint = source["state"].get("rl")
                if (previous.get("exit_policy") not in day_rl.TRAINING_POLICIES
                        or source["cursor"] != previous["count"]
                        or not checkpoint or checkpoint["version"] != day_rl.VERSION):
                    raise ReplayError("Выберите завершённый день обучения текущей версии RL.")
                if (previous["exit_policy"] in day_rl.FLOW_POLICIES) != (config.exit_policy in day_rl.FLOW_POLICIES):
                    raise ReplayError("Выберите таблицу, обученную в том же режиме RL.")
                if previous["day"] >= config.day.isoformat() or previous["interval"] != config.interval:
                    raise ReplayError("День обучения должен быть раньше нового дня и использовать тот же интервал свечей.")
            setup, candles = load_day(app.state.market, config)
            if checkpoint is not None and set(previous["pairs"]) != set(setup["pairs"]):
                raise ReplayError("Для переноса обучения нужны те же пары с полной историей.")
            if checkpoint is not None and ExecutionCosts.from_setup(previous) != ExecutionCosts.from_setup(setup):
                raise ReplayError("Для переноса обучения нужны те же настройки издержек.")
            day_id = days.create(request_id, setup, candles, rl_checkpoint=checkpoint)
        return day_view(require_day(day_id), config.pairs[0])

    @app.post("/api/market-days/{day_id}/repeat", status_code=201)
    def repeat_market_day(day_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)], change: DayRepeat):
        request = {"repeat_from": day_id}
        request_id = str(change.request_id)
        repeat_id = days.duplicate(request_id, request)
        if repeat_id is None:
            source = require_day(day_id)
            previous = source["setup"]
            checkpoint = source["state"].get("rl")
            if (previous.get("exit_policy") not in day_rl.TRAINING_POLICIES or source["cursor"] != previous["count"]
                    or not checkpoint or checkpoint["version"] != day_rl.VERSION):
                raise ReplayError("Для повтора выберите завершённый прогон обучения RL.")
            setup = {
                **previous,
                "request": request,
                "rl_source_id": day_id,
                "rl_pass": previous.get("rl_pass", 1) + 1,
                "rl_previous_net": source["state"]["equity"] - previous["budget"],
            }
            repeat_id = days.create(request_id, setup, source["candles"], rl_checkpoint=checkpoint)
        return day_view(require_day(repeat_id), "")

    @app.get("/api/market-days/{day_id}")
    def get_market_day(day_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)],
                       pair: Annotated[str, Query(max_length=28)] = ""):
        return day_view(require_day(day_id), pair)

    @app.post("/api/market-days/{day_id}/step")
    def move_market_day(day_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)], change: DayStep):
        stored = require_day(day_id)
        if stored["cursor"] != change.cursor:
            raise AgentConflict("Эксперимент уже продвинулся. Загружена актуальная позиция.")
        state, event = step_day(stored)
        days.advance(day_id, stored["cursor"], state, event)
        return day_view(require_day(day_id), change.pair)

    def agent_replay(replay_id):
        row = store.replay(replay_id)
        if not row:
            raise HTTPException(404, "Исторический эксперимент не найден.")
        replay, bars, _, _ = row
        if replay["source"] != "binance-spot":
            raise AgentConflict("Для сессии нужен исторический снимок Binance Spot.")
        return replay, bars

    @app.get("/api/agents/wallet")
    def agent_wallet():
        return agent_store.wallet()

    @app.post("/api/agents/wallet/credit")
    def credit_agent_wallet(credit: Credit):
        agent_store.credit(str(credit.request_id), credit.amount)
        return agent_store.wallet()

    def session_view(session):
        if not session:
            return None
        replay, bars = agent_replay(session["replay_id"])
        return {**session, "asset": replay["asset"], "interval": replay["interval"],
                "count": len(bars), "decisions": agent_store.journal(session["id"])}

    @app.get("/api/agents/session")
    def agent_session():
        return session_view(agent_store.session())

    @app.post("/api/agents/session", status_code=201)
    def start_agent_session(start: AgentStart):
        replay, bars = agent_replay(start.replay_id)
        model_for(agent_store, start.model_id, replay, bars)
        return session_view(agent_store.session(agent_store.start(start.replay_id, start.model_id)))

    @app.post("/api/agents/session/{session_id}/step")
    def step_agent_session(session_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)], step: AgentStep):
        session = agent_store.session(session_id)
        if not session:
            raise HTTPException(404, "Сессия ансамбля не найдена.")
        if not session["active"] or step.cursor != session["cursor"]:
            raise AgentConflict("Позиция сессии изменилась. Обновите журнал и повторите.")
        replay, bars = agent_replay(session["replay_id"])
        model = model_for(agent_store, session["model_id"], replay, bars)
        if step.finish:
            decision = {"at": bars[step.cursor]["time"], "vote": "skip", "up": 0, "down": 0, "agents": []}
        elif model:
            with app.state.training.reserve_inference():
                decision = assess(bars[:step.cursor + 1], replay["interval"], model)
        else:
            decision = assess(bars[:step.cursor + 1], replay["interval"])
        horizon = model[0]["horizon"] if model else 3
        agent_store.save_step(session, decision,
                              lambda balance: advance_state(session, replay, bars, decision, balance, horizon, step.finish))
        return session_view(agent_store.session(session_id))

    @app.exception_handler(WorkerBusy)
    async def worker_busy(_: Request, _error: WorkerBusy):
        return JSONResponse({"detail": "Лаборатория уже выполняет одну задачу с моделью."}, status_code=409)

    @app.exception_handler(SentimentUnavailable)
    async def sentiment_unavailable(_: Request, error: SentimentUnavailable):
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.exception_handler(ReplayError)
    async def invalid_replay(_: Request, error: ReplayError):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.exception_handler(UnknownMarketAsset)
    async def unknown_asset(_: Request, _error: UnknownMarketAsset):
        return JSONResponse({"detail": "Неизвестный рыночный инструмент."}, status_code=404)

    @app.exception_handler(MarketUnavailable)
    async def unavailable(_: Request, error: MarketUnavailable):
        return JSONResponse({"detail": str(error)}, status_code=503, headers={"Retry-After": "15"})

    def validate_asset(asset: str):
        if not SYMBOL.fullmatch(asset) or asset.upper() != asset:
            raise HTTPException(422, "Ожидается символ спотовой пары с USDT.")

    @app.get("/api/market/assets")
    def market_assets():
        return app.state.market.assets()

    @app.get("/api/market/candles/{asset}")
    def market_candles(
        asset: MarketAsset,
        interval: Interval = "15m",
        limit: Annotated[int, Query(ge=2, le=1000)] = 144,
        start: UnixTime = None,
        end: UnixTime = None,
        patterns: bool = False,
    ):
        validate_asset(asset)
        if start is not None and end is not None and end <= start:
            raise HTTPException(422, "Конец периода должен быть позже начала.")
        response = app.state.market.candles(asset, interval, limit, start, end)
        if patterns:
            response["patterns"] = analyze_patterns(response["candles"], INTERVALS[interval])
        return response

    @app.get("/api/market/quote/{asset}")
    def market_quote(asset: MarketAsset):
        validate_asset(asset)
        return app.state.market.quote(asset)

    @app.get("/api/replays")
    def saved_replays(
        before: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
    ):
        return store.replays(before, limit)

    @app.post("/api/replays", status_code=201)
    def create_replay(config: ReplayConfig):
        meta, bars = load_history(app.state.market, config)
        replay_id = store.create_replay(meta, bars)
        return replay_view(store.replay(replay_id), coordinator_archive)

    @app.get("/api/replays/{replay_id}")
    def get_replay(replay_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)]):
        row = store.replay(replay_id)
        if row is None:
            raise HTTPException(404, "Эксперимент не найден.")
        return replay_view(row, coordinator_archive)

    @app.get("/api/replays/{replay_id}/patterns")
    def replay_patterns(
        replay_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)],
        cursor: Annotated[int, Query(ge=0, le=1000)],
    ):
        row = store.replay(replay_id)
        if row is None:
            raise HTTPException(404, "Эксперимент не найден.")
        meta, bars, current, _ = row
        if cursor > current:
            raise HTTPException(409, "Выбранные свечи ещё не открыты в симуляторе.")
        return analyze_patterns(bars[:cursor], INTERVALS[meta["interval"]])

    @app.put("/api/replays/{replay_id}/cursor")
    def move_replay(replay_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)], change: ReplayCursor):
        row, updated = store.set_replay_cursor(replay_id, change.cursor, change.revision)
        if row is None:
            raise HTTPException(404, "Эксперимент не найден.")
        if not updated:
            if change.cursor > row[0]["count"]:
                raise HTTPException(422, "Позиция выходит за границы эксперимента.")
            if change.cursor != row[2]:
                raise HTTPException(409, "Эксперимент изменён в другой вкладке. Загружена актуальная позиция.")
        return replay_view(row, coordinator_archive)

    @app.get("/api/demo/assets")
    def assets():
        return {
            "source": "synthetic",
            "intervals": list(demo.INTERVALS),
            "assets": [
                {"id": asset, "name": item["name"], "ticker": item["ticker"]}
                for asset, item in demo.ASSETS.items()
            ],
        }

    @app.get("/api/demo/candles/{asset}")
    def candles(
        asset: str,
        interval: Literal["5m", "15m", "30m", "1h", "4h"] = "15m",
        limit: Annotated[int, Query(ge=2, le=576)] = 144,
        patterns: bool = False,
    ):
        if asset not in demo.ASSETS:
            raise HTTPException(404, "Неизвестный демоактив.")
        bars = demo.candles(asset, interval)[-limit:]
        response = {"source": "synthetic", "asset": asset, "interval": interval, "candles": bars}
        if patterns:
            response["patterns"] = analyze_patterns(bars, INTERVALS[interval])
        return response

    @app.get("/api/resources")
    def system_resources():
        return resources()

    @app.get("/api/model-runs")
    def saved_model_runs(limit: Annotated[int, Query(ge=1, le=100)] = 25):
        return store.model_runs(limit)

    @app.post("/api/model-runs", status_code=202)
    def create_model_run(config: TrainingConfig):
        return {"id": app.state.training.start(config)}

    @app.get("/api/model-runs/{run}")
    def model_run(run: Annotated[int, PathParam(ge=1, le=2**63 - 1)]):
        result = store.model_run(run)
        if result is None:
            raise HTTPException(404, "Эксперимент с моделями не найден.")
        return result

    @app.post("/api/model-runs/{run}/cancel")
    def cancel_model_run(run: Annotated[int, PathParam(ge=1, le=2**63 - 1)]):
        if store.model_run(run) is None:
            raise HTTPException(404, "Эксперимент с моделями не найден.")
        return {"cancel_requested": app.state.training.cancel(run)}

    @app.post("/api/sentiment")
    def sentiment(config: SentimentConfig):
        if not store.settings()["news_enabled"]:
            raise HTTPException(409, "Разрешите анализ новостей в настройках.")
        return app.state.training.classify(config)

    @app.get("/api/settings", response_model=Settings)
    def get_settings():
        return store.settings()

    @app.put("/api/settings", response_model=Settings)
    def set_settings(settings: Settings):
        return store.update_settings(settings.news_enabled)

    @app.get("/api/events")
    def events(limit: Annotated[int, Query(ge=1, le=200)] = 50):
        return store.events(limit)

    dist = ROOT / "frontend" / "dist"
    if serve_ui and (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
