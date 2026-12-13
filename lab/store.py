import sqlite3
from contextlib import closing, contextmanager
from json import dumps, loads
from pathlib import Path

from .agent_store import migrate_agents
from .day_store import migrate_days


class Store:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as database_connection:
            database_connection.row_factory = sqlite3.Row
            with database_connection:
                yield database_connection

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                news_enabled INTEGER NOT NULL CHECK (news_enabled IN (0, 1))
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY,
                time TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                kind TEXT NOT NULL,
                message TEXT NOT NULL
            )""")
            inserted = db.execute("INSERT OR IGNORE INTO settings VALUES (1, 0)")
            if inserted.rowcount:
                self._log(db, "system", "Создано локальное хранилище лаборатории.")
            if db.execute("PRAGMA user_version").fetchone()[0] < 1:
                db.execute("""CREATE TABLE IF NOT EXISTS market_cache (
                    key TEXT PRIMARY KEY,
                    fetched_at REAL NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )""")
                db.execute("PRAGMA user_version = 1")
            if db.execute("PRAGMA user_version").fetchone()[0] < 2:
                db.execute("""CREATE TABLE IF NOT EXISTS replays (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    config TEXT NOT NULL,
                    candles TEXT NOT NULL,
                    candle_count INTEGER NOT NULL,
                    cursor INTEGER NOT NULL DEFAULT 0 CHECK (cursor BETWEEN 0 AND candle_count),
                    revision INTEGER NOT NULL DEFAULT 0
                )""")
                db.execute("PRAGMA user_version = 2")
            if db.execute("PRAGMA user_version").fetchone()[0] < 3:
                db.execute("""CREATE TABLE IF NOT EXISTS model_runs (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    config TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    stage TEXT NOT NULL DEFAULT 'history',
                    error TEXT,
                    result TEXT,
                    dataset TEXT,
                    artifacts TEXT
                )""")
                db.execute("PRAGMA user_version = 3")
            if db.execute("PRAGMA user_version").fetchone()[0] < 4:
                migrate_agents(db)
                db.execute("PRAGMA user_version = 4")
            if db.execute("PRAGMA user_version").fetchone()[0] < 5:
                migrate_days(db)
                db.execute("PRAGMA user_version = 5")

    def interrupt_model_runs(self):
        with self.connect() as db:
            db.execute("UPDATE model_runs SET status = 'interrupted' WHERE status = 'running'")

    def create_model_run(self, config: dict):
        with self.connect() as db:
            run = db.execute("INSERT INTO model_runs (config) VALUES (?)", (dumps(config),)).lastrowid
            self._log(db, "training", f"Начат эксперимент с моделями №{run}.")
            return run

    def set_model_stage(self, run: int, stage: str):
        with self.connect() as db:
            db.execute("UPDATE model_runs SET stage = ? WHERE id = ?", (stage, run))

    def save_model_dataset(self, run: int, dataset: dict):
        with self.connect() as db:
            db.execute("UPDATE model_runs SET dataset = ? WHERE id = ?", (dumps(dataset, allow_nan=False), run))

    def save_model_checkpoint(self, run: int, result: dict, artifacts: dict):
        with self.connect() as db:
            db.execute("UPDATE model_runs SET result = ?, artifacts = ? WHERE id = ?",
                       (dumps(result, allow_nan=False), dumps(artifacts, allow_nan=False), run))

    def finish_model_run(self, run: int, status: str, error: str | None = None):
        names = {"completed": "завершён", "cancelled": "остановлен", "failed": "завершился ошибкой"}
        with self.connect() as db:
            db.execute("UPDATE model_runs SET status = ?, error = ? WHERE id = ?", (status, error, run))
            self._log(db, "training", f"Эксперимент с моделями №{run} {names[status]}.")

    @staticmethod
    def _model_row(row):
        data = dict(row)
        data["config"] = loads(data["config"])
        if data.get("result"):
            data["result"] = loads(data["result"])
        return data

    def model_runs(self, limit: int):
        with self.connect() as db:
            return [self._model_row(row) for row in db.execute(
                "SELECT id, created_at, config, status, stage FROM model_runs ORDER BY id DESC LIMIT ?", (limit,))]

    def model_run(self, run: int):
        with self.connect() as db:
            row = db.execute("SELECT id, created_at, config, status, stage, error, result FROM model_runs WHERE id = ?",
                             (run,)).fetchone()
            return self._model_row(row) if row else None

    @staticmethod
    def _replay_meta(row):
        return {**loads(row["config"]), "id": row["id"], "created_at": row["created_at"],
                "cursor": row["cursor"], "revision": row["revision"]}

    def replays(self, before: int | None, limit: int):
        with self.connect() as db:
            rows = db.execute("""SELECT id, created_at, config, cursor, revision FROM replays
                WHERE id < coalesce(?, 9223372036854775807) ORDER BY id DESC LIMIT ?""", (before, limit))
            return [self._replay_meta(row) for row in rows]

    def create_replay(self, config: dict, candles: list):
        with self.connect() as db:
            inserted = db.execute("INSERT INTO replays(config, candles, candle_count) VALUES (?, ?, ?)",
                                  (dumps(config), dumps(candles, allow_nan=False), len(candles)))
            replay_id = inserted.lastrowid
            self._log(db, "replay", f"Создан эксперимент №{replay_id} · {config['asset']} · {config['interval']}.")
            return replay_id

    def replay(self, replay_id: int):
        with self.connect() as db:
            row = db.execute("SELECT * FROM replays WHERE id = ?", (replay_id,)).fetchone()
            return self._replay_row(row) if row else None

    def set_replay_cursor(self, replay_id: int, cursor: int, revision: int):
        with self.connect() as db:
            updated = db.execute("""UPDATE replays SET cursor = ?, revision = revision + 1
                WHERE id = ? AND revision = ? AND ? <= candle_count""", (cursor, replay_id, revision, cursor))
            row = db.execute("SELECT * FROM replays WHERE id = ?", (replay_id,)).fetchone()
            return (self._replay_row(row) if row else None), bool(updated.rowcount)

    def _replay_row(self, row):
        return self._replay_meta(row), loads(row["candles"]), row["cursor"], row["revision"]

    def market_snapshot(self, key: str):
        with self.connect() as db:
            row = db.execute("SELECT * FROM market_cache WHERE key = ?", (key,)).fetchone()
            if row:
                return row["fetched_at"], row["latency_ms"], loads(row["payload"])
            return None

    def save_market_snapshot(self, key: str, fetched_at: float, latency_ms: int, payload: dict):
        with self.connect() as db:
            db.execute(
                """INSERT INTO market_cache VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET fetched_at = excluded.fetched_at,
                    latency_ms = excluded.latency_ms, payload = excluded.payload""",
                (key, fetched_at, latency_ms, dumps(payload, allow_nan=False)),
            )
            db.execute("""DELETE FROM market_cache WHERE key IN (
                SELECT key FROM market_cache ORDER BY fetched_at DESC, key LIMIT -1 OFFSET 256
            )""")

    def _log(self, db: sqlite3.Connection, kind: str, message: str):
        db.execute("INSERT INTO events (kind, message) VALUES (?, ?)", (kind, message))

    def settings(self):
        with self.connect() as db:
            row = db.execute("SELECT news_enabled FROM settings WHERE id = 1").fetchone()
            return {"news_enabled": bool(row["news_enabled"])}

    def update_settings(self, news_enabled: bool):
        with self.connect() as db:
            updated = db.execute(
                "UPDATE settings SET news_enabled = ? WHERE id = 1 AND news_enabled != ?",
                (news_enabled, news_enabled),
            )
            if updated.rowcount:
                message = "разрешён" if news_enabled else "отключён"
                self._log(db, "settings", f"Новостной агент {message} в настройках.")
            return {"news_enabled": news_enabled}

    def events(self, limit: int):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
            return [dict(row) for row in rows]
