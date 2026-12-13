from json import dumps, loads


class AgentConflict(Exception):
    pass


def migrate_agents(db):
    db.execute("""CREATE TABLE IF NOT EXISTS agent_account (
        id INTEGER PRIMARY KEY CHECK(id = 1), balance INTEGER NOT NULL CHECK(balance >= 0)
    )""")
    db.execute("INSERT OR IGNORE INTO agent_account VALUES (1, 0)")
    db.execute("""CREATE TABLE IF NOT EXISTS agent_sessions (
        id INTEGER PRIMARY KEY, replay_id INTEGER NOT NULL, model_id INTEGER,
        cursor INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1,
        state TEXT NOT NULL DEFAULT '{}'
    )""")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS agent_single_session ON agent_sessions(active) WHERE active = 1")
    db.execute("""CREATE TABLE IF NOT EXISTS agent_ledger (
        id INTEGER PRIMARY KEY, request_id TEXT UNIQUE, session_id INTEGER,
        kind TEXT NOT NULL, amount INTEGER NOT NULL, balance INTEGER NOT NULL,
        recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        detail TEXT NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS agent_decisions (
        session_id INTEGER NOT NULL, cursor INTEGER NOT NULL, detail TEXT NOT NULL,
        PRIMARY KEY(session_id, cursor)
    )""")


class AgentStore:
    def __init__(self, store):
        self.store = store

    @staticmethod
    def balance(db):
        return db.execute("SELECT balance FROM agent_account WHERE id = 1").fetchone()[0]

    def wallet(self):
        with self.store.connect() as db:
            db.execute("BEGIN")
            return {"balance": self.balance(db), "entries": [
                {**dict(row), "detail": loads(row["detail"])}
                for row in db.execute("""SELECT id, session_id, kind, amount, balance, recorded_at, detail
                    FROM agent_ledger ORDER BY id DESC LIMIT 50""")
            ]}

    def credit(self, request_id, amount):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT amount FROM agent_ledger WHERE request_id = ?", (request_id,)).fetchone()
            balance = self.balance(db)
            if prior:
                if prior["amount"] != amount:
                    raise AgentConflict("Этот идентификатор уже использован для другой суммы.")
                return
            if balance + amount > 100_000_000_00:
                raise AgentConflict("Превышен лимит виртуального остатка.")
            balance += amount
            db.execute("UPDATE agent_account SET balance = ? WHERE id = 1", (balance,))
            db.execute("""INSERT INTO agent_ledger(request_id, kind, amount, balance, detail)
                VALUES (?, 'credit', ?, ?, '{}')""", (request_id, amount, balance))

    def start(self, replay_id, model_id):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM agent_sessions WHERE active = 1").fetchone():
                raise AgentConflict("Сначала завершите текущую сессию ансамбля.")
            return db.execute("INSERT INTO agent_sessions(replay_id, model_id) VALUES (?, ?)",
                              (replay_id, model_id)).lastrowid

    def session(self, session_id=None):
        with self.store.connect() as db:
            if session_id is None:
                row = db.execute("SELECT * FROM agent_sessions ORDER BY id DESC LIMIT 1").fetchone()
            else:
                row = db.execute("SELECT * FROM agent_sessions WHERE id = ?", (session_id,)).fetchone()
            return {**dict(row), "state": loads(row["state"])} if row else None

    def journal(self, session_id):
        with self.store.connect() as db:
            return [loads(row["detail"]) for row in db.execute(
                "SELECT detail FROM agent_decisions WHERE session_id = ? ORDER BY cursor DESC LIMIT 50",
                (session_id,))]

    def save_step(self, session, decision, advance):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT cursor, active FROM agent_sessions WHERE id = ?", (session["id"],)).fetchone()
            if not row or not row["active"] or row["cursor"] != session["cursor"]:
                raise AgentConflict("Позиция сессии изменилась. Обновите журнал и повторите.")
            state, active, fill = advance(self.balance(db))
            cursor = session["cursor"] + 1
            if fill:
                balance = self.balance(db) + fill["amount"]
                db.execute("UPDATE agent_account SET balance = ? WHERE id = 1", (balance,))
                db.execute("""INSERT INTO agent_ledger(session_id, kind, amount, balance, detail)
                    VALUES (?, ?, ?, ?, ?)""",
                           (session["id"], fill["side"], fill["amount"], balance, dumps(fill, allow_nan=False)))
            db.execute("UPDATE agent_sessions SET cursor = ?, active = ?, state = ? WHERE id = ?",
                       (cursor, active, dumps(state, allow_nan=False), session["id"]))
            db.execute("INSERT INTO agent_decisions VALUES (?, ?, ?)",
                       (session["id"], cursor, dumps(decision, allow_nan=False)))

    def model(self, run_id):
        with self.store.connect() as db:
            row = db.execute("SELECT config, result, artifacts FROM model_runs WHERE id = ? AND status = 'completed'",
                             (run_id,)).fetchone()
            return tuple(loads(row[field]) for field in ("config", "result", "artifacts")) if row else None
