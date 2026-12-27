from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent
PRIMARY_REPORT = ROOT.parent / ".local" / "coordinator-primary.json"
DB_PATH = Path(os.environ.get("PAPER_EXCHANGE_DB", ROOT / ".local" / "paper-exchange.sqlite3"))
FEE_RATE = 0.001
STARTING_USDT = 10_000.0
LOCK = threading.RLock()
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT"]
BASE_PRICES = {"BTCUSDT": 67420.0, "ETHUSDT": 3520.0, "BNBUSDT": 610.0, "SOLUSDT": 152.0, "XRPUSDT": 0.61, "ADAUSDT": 0.45, "DOGEUSDT": 0.16, "AVAXUSDT": 36.0, "LINKUSDT": 17.0, "DOTUSDT": 7.2}
INTERVALS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
_ticker_cache: dict[str, tuple[float, dict]] = {}
_demo_origin = time.time()


def db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize() -> None:
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY CHECK(id=1), created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS balances (asset TEXT PRIMARY KEY, total REAL NOT NULL DEFAULT 0, reserved REAL NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS orders (
          id TEXT PRIMARY KEY, client_order_id TEXT UNIQUE, agent_id TEXT NOT NULL, symbol TEXT NOT NULL,
          side TEXT NOT NULL, type TEXT NOT NULL, quantity REAL NOT NULL, price REAL,
          status TEXT NOT NULL, filled_quantity REAL NOT NULL DEFAULT 0, avg_price REAL,
          fee REAL NOT NULL DEFAULT 0, source TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS fills (
          id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL REFERENCES orders(id),
          symbol TEXT NOT NULL, side TEXT NOT NULL, quantity REAL NOT NULL, price REAL NOT NULL,
          fee REAL NOT NULL, source TEXT NOT NULL, time TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ledger (
          id INTEGER PRIMARY KEY AUTOINCREMENT, asset TEXT NOT NULL, delta REAL NOT NULL,
          reason TEXT NOT NULL, order_id TEXT, time TEXT NOT NULL
        );
        PRAGMA user_version=1;
        """)
        conn.execute("INSERT OR IGNORE INTO account(id,created_at) VALUES(1,?)", (utc_now(),))
        conn.execute("INSERT OR IGNORE INTO balances(asset,total,reserved) VALUES('USDT',?,0)", (STARTING_USDT,))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def binance_json(path: str, params: dict | None = None):
    url = "https://api.binance.com/api/v3/" + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "PaperExchange/1.0"})
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.loads(response.read().decode("utf-8"))


def market(symbol: str) -> dict:
    if symbol not in SYMBOLS:
        raise HTTPException(404, "Неизвестный торговый символ")
    now = time.time()
    cached = _ticker_cache.get(symbol)
    if cached and now - cached[0] < 2:
        return cached[1]
    try:
        raw = binance_json("ticker/24hr", {"symbol": symbol})
        data = {"symbol": symbol, "price": float(raw["lastPrice"]), "change_percent": float(raw["priceChangePercent"]),
                "high": float(raw["highPrice"]), "low": float(raw["lowPrice"]), "volume": float(raw["volume"]),
                "source": "binance-spot-public", "as_of": utc_now(), "demo": False}
    except (OSError, ValueError, KeyError, urllib.error.URLError, TimeoutError):
        base = BASE_PRICES[symbol]
        phase = (now - _demo_origin) / 18 + SYMBOLS.index(symbol) * 1.73
        price = base * (1 + 0.006 * math.sin(phase) + 0.001 * math.sin(phase * 2.7))
        data = {"symbol": symbol, "price": price, "change_percent": 0.6 * math.sin(phase),
                "high": price * 1.012, "low": price * 0.988, "volume": 0.0,
                "source": "demo-synthetic", "as_of": utc_now(), "demo": True}
    _ticker_cache[symbol] = (now, data)
    match_limits(data)
    return data


def candles(symbol: str, interval: str, limit: int) -> dict:
    if symbol not in SYMBOLS:
        raise HTTPException(404, "Неизвестный торговый символ")
    if interval not in INTERVALS:
        raise HTTPException(422, "Недопустимый интервал")
    try:
        rows = binance_json("klines", {"symbol": symbol, "interval": interval, "limit": limit})
        bars = [{"time": int(r[0] // 1000), "open": float(r[1]), "high": float(r[2]), "low": float(r[3]), "close": float(r[4]), "volume": float(r[5])} for r in rows]
        source = "binance-spot-public"
    except (OSError, ValueError, KeyError, urllib.error.URLError, TimeoutError):
        seconds = INTERVALS[interval]
        price = BASE_PRICES[symbol]
        seed = SYMBOLS.index(symbol) + seconds / 60
        now = int(time.time())
        bars = []
        for i in range(limit):
            t = now - (limit - i) * seconds
            phase = seed + i * 0.31
            op = price * (1 + 0.015 * math.sin(phase / 8))
            close = op * (1 + 0.0025 * math.sin(phase) + 0.0007 * math.cos(phase * 1.7))
            wiggle = op * (0.001 + abs(math.sin(phase * 0.8)) * 0.0018)
            bars.append({"time": t, "open": op, "high": max(op, close) + wiggle, "low": min(op, close) - wiggle, "close": close, "volume": 10 + abs(80 * math.sin(phase * 1.1))})
        source = "demo-synthetic"
    return {"symbol": symbol, "interval": interval, "candles": bars, "source": source, "timezone": "UTC", "as_of": utc_now(), "demo": source.startswith("demo")}


def order_book(symbol: str, limit: int = 10) -> dict:
    if symbol not in SYMBOLS:
        raise HTTPException(404, "Неизвестный торговый символ")
    try:
        raw = binance_json("depth", {"symbol": symbol, "limit": limit})
        bids = [[float(price), float(quantity)] for price, quantity in raw["bids"]]
        asks = [[float(price), float(quantity)] for price, quantity in raw["asks"]]
        source = "binance-spot-public"
    except (OSError, ValueError, KeyError, urllib.error.URLError, TimeoutError):
        ticker = market(symbol)
        mid = ticker["price"]
        bids = [[mid * (1 - 0.0001 * (i + 1)), 0.01 + (i % 5) * 0.003] for i in range(limit)]
        asks = [[mid * (1 + 0.0001 * (i + 1)), 0.012 + (i % 4) * 0.002] for i in range(limit)]
        source = "demo-synthetic"
    return {"symbol": symbol, "bids": bids, "asks": asks, "source": source, "demo": source.startswith("demo"), "as_of": utc_now()}


def balances_map(conn: sqlite3.Connection) -> dict[str, dict[str, float]]:
    return {r["asset"]: {"total": r["total"], "reserved": r["reserved"], "available": r["total"] - r["reserved"]} for r in conn.execute("SELECT * FROM balances ORDER BY asset")}


def match_limits(ticker: dict) -> None:
    with LOCK, db() as conn:
        pending = conn.execute("SELECT * FROM orders WHERE status='OPEN' AND symbol=?", (ticker["symbol"],)).fetchall()
        for order in pending:
            crosses = ticker["price"] <= order["price"] if order["side"] == "BUY" else ticker["price"] >= order["price"]
            if crosses:
                execution_price = min(ticker["price"], order["price"]) if order["side"] == "BUY" else max(ticker["price"], order["price"])
                fill(conn, order, execution_price, ticker["source"])


def fill(conn: sqlite3.Connection, order, price: float, source: str) -> None:
    base, quote = order["symbol"][:-4], order["symbol"][-4:]
    qty = order["quantity"]
    fee = qty * price * FEE_RATE
    if order["side"] == "BUY":
        conn.execute("UPDATE balances SET reserved=MAX(0,reserved-?) WHERE asset=?", (qty * order["price"] * (1 + FEE_RATE) if order["type"] == "LIMIT" else 0, quote))
        conn.execute("INSERT INTO balances(asset,total,reserved) VALUES(?,?,0) ON CONFLICT(asset) DO UPDATE SET total=total+excluded.total", (base, qty))
        conn.execute("UPDATE balances SET total=total-? WHERE asset=?", (qty * price + fee, quote))
        conn.execute("INSERT INTO ledger(asset,delta,reason,order_id,time) VALUES(?,?,?,?,?)", (quote, -(qty * price + fee), "BUY", order["id"], utc_now()))
        conn.execute("INSERT INTO ledger(asset,delta,reason,order_id,time) VALUES(?,?,?,?,?)", (base, qty, "BUY", order["id"], utc_now()))
    else:
        conn.execute("UPDATE balances SET reserved=MAX(0,reserved-?) WHERE asset=?", (qty if order["type"] == "LIMIT" else 0, base))
        conn.execute("UPDATE balances SET total=total-? WHERE asset=?", (qty, base))
        conn.execute("INSERT INTO balances(asset,total,reserved) VALUES(?,?,0) ON CONFLICT(asset) DO UPDATE SET total=total+excluded.total", (quote, qty * price - fee))
        conn.execute("INSERT INTO ledger(asset,delta,reason,order_id,time) VALUES(?,?,?,?,?)", (base, -qty, "SELL", order["id"], utc_now()))
        conn.execute("INSERT INTO ledger(asset,delta,reason,order_id,time) VALUES(?,?,?,?,?)", (quote, qty * price - fee, "SELL", order["id"], utc_now()))
    conn.execute("INSERT INTO fills(order_id,symbol,side,quantity,price,fee,source,time) VALUES(?,?,?,?,?,?,?,?)", (order["id"], order["symbol"], order["side"], qty, price, fee, source, utc_now()))
    conn.execute("UPDATE orders SET status='FILLED',filled_quantity=?,avg_price=?,fee=?,source=?,updated_at=? WHERE id=?", (qty, price, fee, source, utc_now(), order["id"]))


class OrderRequest(BaseModel):
    agent_id: str = Field(default="web-ui", min_length=1, max_length=80)
    client_order_id: str | None = Field(default=None, max_length=100)
    symbol: str
    side: Literal["BUY", "SELL"]
    type: Literal["MARKET", "LIMIT"] = "MARKET"
    quantity: float = Field(gt=0, le=1_000_000)
    price: float | None = Field(default=None, gt=0)


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize()
    yield


app = FastAPI(title="Paper Exchange API", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "mode": "paper-trading", "real_orders": False, "as_of": utc_now()}


@app.get("/api/v1/strategies/primary")
def primary_strategy():
    try:
        report = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"strategy": None}
    settings = report["primary_allocation"]
    strategy = report[settings["mode"]]
    return {"strategy": {"id": settings["mode"], "label": settings.get("label"), "pairs": settings["pairs"],
                         "full": strategy["full"], "years": strategy["years"]}}


@app.get("/api/v1/markets")
def markets():
    return {"symbols": SYMBOLS, "source": "public-spot-data-or-labeled-demo", "timezone": "UTC"}


@app.get("/api/v1/market/{symbol}")
def get_market(symbol: str):
    return market(symbol.upper())


@app.get("/api/v1/market/{symbol}/candles")
def get_candles(symbol: str, interval: str = "15m", limit: int = Query(120, ge=20, le=500)):
    return candles(symbol.upper(), interval, limit)


@app.get("/api/v1/market/{symbol}/depth")
def get_depth(symbol: str, limit: int = Query(10, ge=5, le=100)):
    return order_book(symbol.upper(), limit)


@app.get("/api/v1/account")
def account():
    with db() as conn:
        balances = balances_map(conn)
        equity = balances.get("USDT", {}).get("total", 0)
        positions = []
        for asset, bal in balances.items():
            if asset == "USDT" or bal["total"] <= 0:
                continue
            symbol = asset + "USDT"
            try:
                px = market(symbol)["price"]
            except HTTPException:
                px = 0
            positions.append({"asset": asset, **bal, "price": px, "value_usdt": bal["total"] * px})
            equity += bal["total"] * px
        open_orders = conn.execute("SELECT COUNT(*) FROM orders WHERE status='OPEN'").fetchone()[0]
        return {"mode": "VIRTUAL", "initial_balance": STARTING_USDT, "fee_rate": FEE_RATE,
                "balances": balances, "positions": positions, "equity_usdt": equity,
                "free_usdt": balances.get("USDT", {}).get("available", 0), "open_orders": open_orders,
                "real_orders_enabled": False, "as_of": utc_now()}


def order_dict(row: sqlite3.Row) -> dict:
    return {key: row[key] for key in row.keys()}


@app.get("/api/v1/orders")
def orders(status: str | None = None, limit: int = Query(100, ge=1, le=500)):
    with db() as conn:
        query = "SELECT * FROM orders"
        params: list = []
        if status:
            query += " WHERE status=?"
            params.append(status.upper())
        rows = conn.execute(query + " ORDER BY created_at DESC LIMIT ?", (*params, limit)).fetchall()
        return {"orders": [order_dict(r) for r in rows]}


@app.get("/api/v1/fills")
def fills(limit: int = Query(100, ge=1, le=500)):
    with db() as conn:
        rows = conn.execute("SELECT * FROM fills ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return {"fills": [order_dict(r) for r in rows]}


@app.post("/api/v1/orders")
def create_order(payload: OrderRequest):
    symbol = payload.symbol.upper()
    if symbol not in SYMBOLS:
        raise HTTPException(422, "Неизвестная пара")
    if payload.type == "LIMIT" and payload.price is None:
        raise HTTPException(422, "Для лимитного ордера укажите price")
    ticker = market(symbol)
    base, quote = symbol[:-4], symbol[-4:]
    price = ticker["price"] if payload.type == "MARKET" else payload.price
    now = utc_now()
    oid = str(uuid.uuid4())
    with LOCK, db() as conn:
        if payload.client_order_id:
            old = conn.execute("SELECT * FROM orders WHERE client_order_id=?", (payload.client_order_id,)).fetchone()
            if old:
                return {"order": order_dict(old), "duplicate": True}
        bal = balances_map(conn)
        if payload.side == "BUY":
            needed = payload.quantity * price * (1 + FEE_RATE)
            if bal.get(quote, {}).get("available", 0) + 1e-10 < needed:
                raise HTTPException(400, "Недостаточно свободного виртуального USDT")
        elif bal.get(base, {}).get("available", 0) + 1e-12 < payload.quantity:
            raise HTTPException(400, f"Недостаточно свободного виртуального {base}")
        status = "OPEN" if payload.type == "LIMIT" else "NEW"
        conn.execute("INSERT INTO orders(id,client_order_id,agent_id,symbol,side,type,quantity,price,status,source,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                     (oid, payload.client_order_id, payload.agent_id, symbol, payload.side, payload.type, payload.quantity, price, status, ticker["source"], now, now))
        if payload.type == "LIMIT":
            if payload.side == "BUY":
                conn.execute("UPDATE balances SET reserved=reserved+? WHERE asset='USDT'", (payload.quantity * price * (1 + FEE_RATE),))
            else:
                conn.execute("UPDATE balances SET reserved=reserved+? WHERE asset=?", (payload.quantity, base))
        else:
            row = conn.execute("SELECT * FROM orders WHERE id=?", (oid,)).fetchone()
            fill(conn, row, ticker["price"], ticker["source"])
        row = conn.execute("SELECT * FROM orders WHERE id=?", (oid,)).fetchone()
        return {"order": order_dict(row), "duplicate": False}


@app.delete("/api/v1/orders/{order_id}")
def cancel_order(order_id: str):
    with LOCK, db() as conn:
        row = conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Ордер не найден")
        if row["status"] != "OPEN":
            raise HTTPException(409, "Отменить можно только открытый лимитный ордер")
        base, quote = row["symbol"][:-4], row["symbol"][-4:]
        reserve = row["quantity"] * row["price"] * (1 + FEE_RATE) if row["side"] == "BUY" else row["quantity"]
        conn.execute("UPDATE balances SET reserved=MAX(0,reserved-?) WHERE asset=?", (reserve, quote if row["side"] == "BUY" else base))
        conn.execute("UPDATE orders SET status='CANCELED',updated_at=? WHERE id=?", (utc_now(), order_id))
        return {"order": order_dict(conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone())}


@app.post("/api/v1/account/reset")
def reset_account():
    with LOCK, db() as conn:
        conn.execute("DELETE FROM fills")
        conn.execute("DELETE FROM ledger")
        conn.execute("DELETE FROM orders")
        conn.execute("DELETE FROM balances")
        conn.execute("INSERT INTO balances(asset,total,reserved) VALUES('USDT',?,0)", (STARTING_USDT,))
        return {"reset": True, "initial_balance": STARTING_USDT, "as_of": utc_now()}
