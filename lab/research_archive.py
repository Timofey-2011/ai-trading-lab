"""Local Parquet storage for immutable snapshots and as-of liquidity queries."""

import json
import os
from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .market import SYMBOL


ROOT = Path(".local/research")
CANDLE_COLUMNS = ("time", "close_time", "open", "high", "low", "close", "volume", "closed")


def _write(path, statement, params):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp, duckdb.connect(config={"threads": 1, "memory_limit": "256MB"}) as db:
        candidate = Path(temp) / "snapshot.parquet"
        db.sql(statement, params=params).write_parquet(str(candidate))
        try:
            os.link(candidate, path)
        except FileExistsError:
            if candidate.read_bytes() != path.read_bytes():
                raise ValueError(f"Снимок {path.name} уже существует с другим содержимым.") from None


def _candle_path(root, day, pairs):
    signature = sha256(",".join(pairs).encode()).hexdigest()[:16]
    return root / "candles-v1" / f"{day.isoformat()}-{signature}.parquet"


def write_minutes(root, day, minutes, provenance):
    rows = [(pair, *(bar[key] for key in CANDLE_COLUMNS)) for pair, bars in minutes.items() for bar in bars]
    types = ("VARCHAR", "BIGINT", "BIGINT", "DOUBLE", "DOUBLE", "DOUBLE", "DOUBLE", "DOUBLE", "BOOLEAN")
    columns = ", ".join(f'unnest(?::{cast}[]) AS "{name}"' for cast, name in
                        zip(types, ("pair", *CANDLE_COLUMNS), strict=True))
    _write(_candle_path(root, day, minutes), f"SELECT {columns}, ?::VARCHAR AS provenance",
           [*map(list, zip(*rows, strict=True)), json.dumps(provenance, allow_nan=False)])


def read_minutes(root, day, pairs):
    path = _candle_path(root, day, pairs)
    if not path.is_file():
        return None
    with duckdb.connect(config={"threads": 1, "memory_limit": "256MB"}) as db:
        rows = db.read_parquet(str(path)).order('pair, "time"').fetchall()
    minutes = {pair: [] for pair in pairs}
    for pair, *payload, _ in rows:
        minutes[pair].append(dict(zip(CANDLE_COLUMNS, payload, strict=True)))
    return minutes, json.loads(rows[0][-1])


def normalize_depth(snapshot):
    source, pair, at = (snapshot[key] for key in ("source", "pair", "observed_ms"))
    if not isinstance(source, str) or not source.strip() or len(source) > 160:
        raise ValueError("У слепка стакана должен быть указан источник.")
    if not isinstance(pair, str) or pair != pair.upper() or not SYMBOL.fullmatch(pair):
        raise ValueError("Нужна спотовая пара с USDT.")
    if type(at) is not int or not 1_000_000_000_000 <= at <= 4_102_444_800_000:
        raise ValueError("observed_ms должен быть временем UTC в миллисекундах Unix.")
    normalized = {}
    for side in ("bids", "asks"):
        levels = [[float(price), float(quantity)] for price, quantity in snapshot[side]]
        if not 1 <= len(levels) <= 5000 or any(not isfinite(price) or not isfinite(quantity)
                                               or price <= 0 or quantity <= 0 for price, quantity in levels):
            raise ValueError("Уровни стакана должны содержать положительные цену и объём.")
        if len({level[0] for level in levels}) != len(levels):
            raise ValueError("В снимке повторяются ценовые уровни.")
        normalized[side] = sorted(levels, key=lambda level: level[0], reverse=side == "bids")
    if normalized["bids"][0][0] >= normalized["asks"][0][0]:
        raise ValueError("Лучший bid должен быть ниже лучшего ask.")
    update_id = snapshot.get("update_id")
    if update_id is not None and (type(update_id) is not int or update_id < 0):
        raise ValueError("update_id должен быть неотрицательным целым.")
    return {"source": source, "pair": pair, "observed_ms": at, **normalized,
            **({"update_id": update_id} if update_id is not None else {})}


def write_depth(root, snapshot):
    row = normalize_depth(snapshot)
    source_key = sha256(row["source"].encode()).hexdigest()[:16]
    path = root / "depth-v1" / row["pair"] / f"{row['observed_ms']}-{source_key}.parquet"
    payload = json.dumps(row, separators=(",", ":"), allow_nan=False)
    if path.exists():
        with duckdb.connect(config={"threads": 1, "memory_limit": "256MB"}) as db:
            [(previous,)] = db.read_parquet(str(path)).project("payload").fetchall()
        if previous != payload:
            raise ValueError("Уже есть другой снимок для этого времени и источника.")
        return
    _write(path, "SELECT ?::BIGINT AS observed_ms, ?::VARCHAR AS payload", [row["observed_ms"], payload])


def write_depth_day(root, day, snapshots):
    rows = [normalize_depth(snapshot) for snapshot in snapshots]
    if not rows:
        raise ValueError("Для импорта нужен хотя бы один снимок.")
    source, pair = rows[0]["source"], rows[0]["pair"]
    timestamps = [row["observed_ms"] for row in rows]
    if timestamps != sorted(set(timestamps)) or any(
        row["pair"] != pair or row["source"] != source
        or datetime.fromtimestamp(row["observed_ms"] // 1000, timezone.utc).date() != day
        for row in rows
    ):
        raise ValueError("Дневной архив должен содержать упорядоченные снимки одной пары и источника за дату UTC.")
    source_key = sha256(source.encode()).hexdigest()[:16]
    path = root / "depth-daily-v1" / pair / f"{day.isoformat()}-{source_key}.parquet"
    payloads = [json.dumps(row, separators=(",", ":"), allow_nan=False) for row in rows]
    _write(path, "SELECT unnest(?::BIGINT[]) AS observed_ms, unnest(?::VARCHAR[]) AS payload",
           [timestamps, payloads])


def read_depth_rows(root, pair, first, last):
    folder = root / "depth-v1" / pair
    files = [str(file) for file in folder.glob("*.parquet") if first <= int(file.stem.split("-")[0]) <= last]
    first_date = datetime.fromtimestamp(first // 1000, timezone.utc).date().isoformat()
    last_date = datetime.fromtimestamp(last // 1000, timezone.utc).date().isoformat()
    daily = root / "depth-daily-v1" / pair
    files.extend(str(file) for file in daily.glob("*.parquet") if first_date <= file.name[:10] <= last_date)
    if not files:
        return []
    with duckdb.connect(config={"threads": 1, "memory_limit": "256MB"}) as db:
        rows = db.execute("""SELECT payload FROM read_parquet(?) WHERE observed_ms BETWEEN ? AND ?
                             QUALIFY row_number() OVER (PARTITION BY observed_ms ORDER BY payload) = 1
                             ORDER BY observed_ms""", [files, first, last]).fetchall()
    return [json.loads(payload) for (payload,) in rows]


def read_depth(root, pair, at, max_age_ms):
    snapshots = read_depth_rows(root, pair, at - max_age_ms, at)
    if not snapshots:
        return None
    snapshot = snapshots[-1]
    bid, ask = snapshot["bids"][0][0], snapshot["asks"][0][0]
    mid = (bid + ask) / 2
    return {**snapshot, "spread_bps": 10_000 * (ask - bid) / mid, "age_ms": at - snapshot["observed_ms"],
            "bid_depth_10bps_usdt": sum(price * qty for price, qty in snapshot["bids"] if price >= mid * .999),
            "ask_depth_10bps_usdt": sum(price * qty for price, qty in snapshot["asks"] if price <= mid * 1.001)}
