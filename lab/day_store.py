from json import dumps, loads

from .agent_store import AgentConflict
from .day_rl import RL_POLICIES, new_checkpoint


def migrate_days(db):
    db.execute("""CREATE TABLE IF NOT EXISTS market_days (
        id INTEGER PRIMARY KEY, setup TEXT NOT NULL, candles TEXT NOT NULL,
        cursor INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL,
        request_id TEXT UNIQUE NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS market_day_events (
        day_id INTEGER NOT NULL, cursor INTEGER NOT NULL, event TEXT NOT NULL,
        PRIMARY KEY(day_id, cursor)
    )""")


class DayStore:
    def __init__(self, store):
        self.store = store

    def list(self):
        with self.store.connect() as db:
            return [{"id": row["id"], "cursor": row["cursor"], **loads(row["setup"])}
                    for row in db.execute("SELECT id, cursor, setup FROM market_days ORDER BY id DESC LIMIT 50")]

    def duplicate(self, request_id, request):
        with self.store.connect() as db:
            row = db.execute("SELECT id, setup FROM market_days WHERE request_id = ?", (request_id,)).fetchone()
            return self._existing(row, request)

    @staticmethod
    def _existing(row, request):
        if row:
            if loads(row["setup"])["request"] != request:
                raise AgentConflict("Этот запрос уже использован для другого эксперимента.")
            return row["id"]
        return None

    def create(self, request_id, setup, candles, *, rl_checkpoint=None):
        state = {"cash": setup["budget"], "positions": {}, "orders": [], "equity": setup["budget"], "fees": 0,
                 "fills": [], "peak_equity": setup["budget"], "max_drawdown_pct": 0.0}
        if setup.get("exit_policy") in RL_POLICIES:
            state["rl"] = new_checkpoint(rl_checkpoint)
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id, setup FROM market_days WHERE request_id = ?", (request_id,)).fetchone()
            existing = self._existing(row, setup["request"])
            if existing is not None:
                return existing
            return db.execute("INSERT INTO market_days(setup, candles, state, request_id) VALUES (?, ?, ?, ?)",
                              (dumps(setup), dumps(candles, allow_nan=False), dumps(state), request_id)).lastrowid

    def load(self, day_id):
        with self.store.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM market_days WHERE id = ?", (day_id,)).fetchone()
            if not row:
                return None
            events = [loads(item["event"]) for item in db.execute(
                "SELECT event FROM market_day_events WHERE day_id = ? ORDER BY cursor DESC LIMIT 40", (day_id,))]
            return {"id": day_id, "cursor": row["cursor"], "setup": loads(row["setup"]),
                    "candles": loads(row["candles"]), "state": loads(row["state"]), "events": events}

    def advance(self, day_id, cursor, state, event):
        with self.store.connect() as db:
            result = db.execute("UPDATE market_days SET cursor = cursor + 1, state = ? WHERE id = ? AND cursor = ?",
                                (dumps(state, allow_nan=False), day_id, cursor))
            if result.rowcount != 1:
                raise AgentConflict("Эксперимент уже продвинулся в другой вкладке. Загружена актуальная позиция.")
            db.execute("INSERT INTO market_day_events VALUES (?, ?, ?)", (day_id, cursor + 1, dumps(event, allow_nan=False)))
