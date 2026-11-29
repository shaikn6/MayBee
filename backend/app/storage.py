import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from app.schemas import UtteranceTelemetry
from app.services.chromatic_encoder import MAX_CHROMA, MIN_CHROMA, make_color
from app.services.graphify import style_vector

MIGRATIONS = (
    (
        """CREATE TABLE users (
            user_id TEXT PRIMARY KEY, name TEXT NOT NULL, bio TEXT NOT NULL,
            created_at TEXT NOT NULL, is_seed INTEGER NOT NULL
        )""",
        """CREATE TABLE turns (
            turn_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
            sender_id TEXT NOT NULL REFERENCES users(user_id), text TEXT NOT NULL,
            timestamp TEXT NOT NULL, intent_label TEXT NOT NULL, intent_scores TEXT NOT NULL,
            chroma REAL NOT NULL, authenticity REAL NOT NULL, abstained INTEGER NOT NULL,
            style TEXT NOT NULL, created_at TEXT NOT NULL, chroma_urgency REAL NOT NULL,
            tokens TEXT NOT NULL
        )""",
        "CREATE INDEX turns_session_timestamp ON turns(session_id, timestamp)",
        "CREATE INDEX turns_sender ON turns(sender_id)",
    ),
    (
        """CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY, created_by TEXT, created_at TEXT NOT NULL
        )""",
        """CREATE TABLE session_participants (
            session_id TEXT NOT NULL REFERENCES sessions(session_id),
            user_id TEXT NOT NULL, PRIMARY KEY(session_id, user_id)
        )""",
        "CREATE INDEX turns_timestamp ON turns(timestamp)",
        """INSERT INTO sessions (session_id, created_by, created_at)
           SELECT first.session_id, NULL, first.created_at FROM turns AS first
           JOIN (SELECT min(rowid) AS first_row FROM turns GROUP BY session_id) AS legacy
           ON first.rowid = legacy.first_row""",
        """INSERT INTO session_participants (session_id, user_id)
           SELECT DISTINCT session_id, sender_id FROM turns""",
    ),
    (
        # Version 2 allowed invitations before either participant had a user row.
        """INSERT INTO users (user_id, name, bio, created_at, is_seed)
           SELECT p.user_id, p.user_id, '', min(s.created_at), 0
           FROM session_participants AS p JOIN sessions AS s ON s.session_id = p.session_id
           WHERE NOT EXISTS (SELECT 1 FROM users AS u WHERE u.user_id = p.user_id)
           GROUP BY p.user_id""",
        """CREATE TABLE sessions_new (
            session_id TEXT PRIMARY KEY,
            created_by TEXT REFERENCES users(user_id) ON DELETE SET NULL,
            created_at TEXT NOT NULL
        )""",
        """INSERT INTO sessions_new (session_id, created_by, created_at)
           SELECT s.session_id, u.user_id, s.created_at FROM sessions AS s
           LEFT JOIN users AS u ON u.user_id = s.created_by""",
        """CREATE TABLE session_participants_new (
            session_id TEXT NOT NULL REFERENCES sessions_new(session_id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
            PRIMARY KEY(session_id, user_id)
        )""",
        """INSERT INTO session_participants_new (session_id, user_id)
           SELECT session_id, user_id FROM session_participants""",
        "DROP TABLE session_participants",
        "DROP TABLE sessions",
        "ALTER TABLE sessions_new RENAME TO sessions",
        "ALTER TABLE session_participants_new RENAME TO session_participants",
        "CREATE INDEX session_participants_user ON session_participants(user_id, session_id)",
    ),
)

NO_PARTICIPANTS = """NOT EXISTS (
    SELECT 1 FROM session_participants AS p WHERE p.session_id = s.session_id
)"""
NO_TURNS = "NOT EXISTS (SELECT 1 FROM turns AS t WHERE t.session_id = s.session_id)"
ERASE_COUNTS = dict(turns_deleted=0, user_deleted=0, sessions_deleted=0, memberships_removed=0)


def utc_text(timestamp):
    return timestamp.astimezone(UTC).isoformat(timespec="microseconds")


def now_text():
    return utc_text(datetime.now(UTC))


def retention_cutoff(days):
    return utc_text(datetime.now(UTC) - timedelta(days=days))


class SQLiteStore:
    def __init__(self, directory=None):
        if directory is None:
            directory = Path(os.getenv("MAYBEE_DATA_DIR", "./data")).expanduser().absolute()
        path = self.path = directory / "maybee.db"
        marker = directory / ".maybee-initialized"
        self.db = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            # Keep evidence of initialization if the database is moved or deleted.
            existing = any(os.path.lexists(file) for file in (path, marker, path.with_suffix(".db-wal")))
            if existing and path.stat().st_size == 0:
                raise sqlite3.DatabaseError("database file is empty")
            mode = "rw" if existing else "rwc"
            self.db = sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA busy_timeout = 5000")
            self.db.execute("PRAGMA foreign_keys = ON")
            if self.db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("integrity check failed")
            self._migrate(existing)
            if self.db.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise sqlite3.DatabaseError("could not enable WAL")
            self.db.execute("PRAGMA secure_delete = ON")
            marker.touch(exist_ok=True)
        except (OSError, sqlite3.Error) as error:
            if self.db is not None:
                self.db.close()
            raise RuntimeError(f"Could not open maybee database at {path}: {error}") from error

    def _migrate(self, existing):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not existing:
                self.db.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
            version = self.db.execute("SELECT max(version) FROM schema_version").fetchone()[0] or 0
            if (existing and version < 1) or version > len(MIGRATIONS):
                raise sqlite3.DatabaseError(f"unsupported schema version {version}")
            for number, statements in enumerate(MIGRATIONS[version:], start=version + 1):
                for statement in statements:
                    self.db.execute(statement)
                self.db.execute("INSERT INTO schema_version VALUES (?)", (number,))

    @contextmanager
    def snapshot(self):
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN")
            yield db

    def turn_watermark(self, db):
        return db.execute("SELECT coalesce(max(rowid), 0) FROM turns").fetchone()[0]

    def users(self, db=None, *, excluded_user=None):
        return (db or self.db).execute(
            "SELECT * FROM users WHERE user_id IS NOT ? OR is_seed ORDER BY rowid",
            (excluded_user,),
        )

    def has_user(self, user_id):
        return self.db.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,)).fetchone() is not None

    def create_session(self, session_id, created_by, participants):
        inserted = self.db.execute(
            """INSERT INTO sessions (session_id, created_by, created_at)
               VALUES (?, ?, ?) ON CONFLICT(session_id) DO NOTHING""",
            (session_id, created_by, now_text()),
        ).rowcount
        if inserted:
            self.db.executemany("INSERT INTO session_participants (session_id, user_id) VALUES (?, ?)",
                                ((session_id, user_id) for user_id in participants))
        return bool(inserted)

    def is_member(self, principal, session_id):
        """Return None for an unknown session, otherwise whether access is allowed."""
        row = self.db.execute(
            """SELECT EXISTS (
                   SELECT 1 FROM session_participants WHERE session_id = s.session_id AND user_id = ?
               ) FROM sessions AS s WHERE s.session_id = ?""",
            (principal.user_id, session_id),
        ).fetchone()
        return None if row is None else principal.admin or bool(row[0])

    def sessions_for(self, user_id):
        rows = self.db.execute(
            """SELECT s.*, p.user_id FROM session_participants AS member
               JOIN sessions AS s ON s.session_id = member.session_id
               JOIN session_participants AS p ON p.session_id = s.session_id
               WHERE member.user_id = ?
               ORDER BY s.created_at DESC, s.session_id, p.user_id""",
            (user_id,),
        )
        sessions = {}
        for row in rows:
            session = sessions.setdefault(row["session_id"], {
                "session_id": row["session_id"], "created_by": row["created_by"],
                "created_at": row["created_at"], "participants": [],
            })
            session["participants"].append(row["user_id"])
        return list(sessions.values())

    def add_participant(self, session_id, user_id):
        self.db.execute(
            """INSERT INTO session_participants (session_id, user_id) VALUES (?, ?)
               ON CONFLICT(session_id, user_id) DO NOTHING""",
            (session_id, user_id),
        )

    def save_user(self, user_id, name, bio="", is_seed=False):
        self.db.execute("""INSERT INTO users (user_id, name, bio, created_at, is_seed)
                        VALUES (?, ?, ?, ?, ?) ON CONFLICT(user_id) DO NOTHING""",
                        (user_id, name, bio, now_text(), is_seed))

    def save_turn(self, turn):
        self.save_user(turn.sender_id, turn.sender_id)
        self.db.execute(
            """INSERT INTO turns (
                turn_id, session_id, sender_id, text, timestamp, intent_label, intent_scores,
                chroma, authenticity, abstained, style, created_at, chroma_urgency, tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (turn.turn_id, turn.session_id, turn.sender_id, turn.text, utc_text(turn.timestamp),
             turn.intent_label, json.dumps(turn.intent_scores), turn.color.c, turn.authenticity,
             turn.abstained, json.dumps(style_vector(turn.text).tolist()), now_text(),
             turn.chroma_urgency, json.dumps([token.model_dump() for token in turn.tokens])),
        )

    def turns(self, db=None, *, after=None, cutoff=None, excluded_user=None):
        conditions = ["rowid > ?"]
        values = [after if after is not None else 0]
        # Use the rowid range for catch-up instead of scanning the timestamp index.
        table = "turns NOT INDEXED" if after is not None else "turns"
        if cutoff is not None:
            conditions.append("timestamp >= ?")
            values.append(cutoff)
        if excluded_user is not None:
            conditions.append("sender_id != ?")
            values.append(excluded_user)
        if cutoff is not None or excluded_user is not None:
            # Replay only turns whose session will survive the maintenance transaction.
            conditions.append("""NOT EXISTS (
                SELECT 1 FROM sessions AS s WHERE s.session_id = turns.session_id
                AND NOT EXISTS (
                    SELECT 1 FROM session_participants AS p
                    WHERE p.session_id = s.session_id AND p.user_id IS NOT ?
                )
            )""")
            values.append(excluded_user)
        where = " AND ".join(conditions)
        rows = (db or self.db).execute(f"SELECT * FROM {table} WHERE {where} ORDER BY timestamp, rowid", values)
        for row in rows:
            data = dict(row)
            style = np.array(json.loads(data.pop("style")), dtype=float)
            style.setflags(write=False)
            urgency = (data["chroma"] - MIN_CHROMA) / (MAX_CHROMA - MIN_CHROMA)
            data["color"] = make_color(data["intent_label"], urgency, data["authenticity"])
            data["embedding_id"] = data["turn_id"]
            data["intent_scores"] = json.loads(data["intent_scores"])
            data["tokens"] = json.loads(data["tokens"])
            yield UtteranceTelemetry.model_validate(data), style

    def count_turns(self):
        return self.db.execute("SELECT count(*) FROM turns").fetchone()[0]

    def has_expired_data(self, cutoff):
        return self.db.execute(
            f"""SELECT 1 FROM turns WHERE timestamp < ?
                UNION ALL SELECT 1 FROM sessions AS s
                WHERE {NO_PARTICIPANTS} OR (s.created_at < ? AND {NO_TURNS}) LIMIT 1""",
            (cutoff, cutoff),
        ).fetchone() is not None

    def _delete_orphan_turns(self):
        return self.db.execute(
            f"DELETE FROM turns WHERE session_id IN (SELECT s.session_id FROM sessions AS s WHERE {NO_PARTICIPANTS})"
        ).rowcount

    def expire(self, cutoff):
        turns = self.db.execute("DELETE FROM turns WHERE timestamp < ?", (cutoff,)).rowcount
        turns += self._delete_orphan_turns()
        sessions = self.db.execute(
            f"DELETE FROM sessions AS s WHERE {NO_PARTICIPANTS} OR (s.created_at < ? AND {NO_TURNS})",
            (cutoff,),
        ).rowcount
        return {"turns_deleted": turns, "sessions_deleted": sessions}

    def has_user_data(self, user_id):
        return self.db.execute(
            """SELECT 1 FROM users WHERE user_id = ? AND is_seed = 0
               UNION ALL SELECT 1 FROM turns WHERE sender_id = ?
               UNION ALL SELECT 1 FROM session_participants WHERE user_id = ?
               UNION ALL SELECT 1 FROM sessions WHERE created_by = ? LIMIT 1""", (user_id,) * 4
        ).fetchone() is not None

    def checkpoint(self):
        # A separate connection lets SQLite coordinate the checkpoint with active requests.
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()

    def erase(self, user_id):
        turns = self.db.execute("DELETE FROM turns WHERE sender_id = ?", (user_id,)).rowcount
        memberships = self.db.execute(
            "SELECT count(*) FROM session_participants WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
        users = self.db.execute("DELETE FROM users WHERE user_id = ? AND is_seed = 0", (user_id,)).rowcount
        # Seed users keep their profile, so their references need explicit cleanup.
        if not users:
            self.db.execute("DELETE FROM session_participants WHERE user_id = ?", (user_id,))
            self.db.execute("UPDATE sessions SET created_by = NULL WHERE created_by = ?", (user_id,))
        turns += self._delete_orphan_turns()
        sessions = self.db.execute(f"DELETE FROM sessions AS s WHERE {NO_PARTICIPANTS}").rowcount
        return {"turns_deleted": turns, "user_deleted": users,
                "sessions_deleted": sessions, "memberships_removed": memberships}

    def close(self):
        self.db.close()
