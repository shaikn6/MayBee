import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.services.graphify import style_mix, style_vector
from app.services.vectors import embedding
from app.storage import MIGRATIONS, SQLiteStore, utc_text


def post_turn(client, sender_id, text, timestamp=None, *, session_id="private"):
    message = {"session_id": session_id, "sender_id": sender_id, "text": text}
    if timestamp is not None:
        message["timestamp"] = timestamp.isoformat()
    response = client.post("/api/chat/analyze", json=message)
    assert response.status_code == 200
    return response.json()


def test_schema_migrations_are_idempotent(data_dir):
    for _ in range(2):
        store = SQLiteStore()
        try:
            assert [row[0] for row in store.db.execute("SELECT version FROM schema_version ORDER BY version")] == [
                *range(1, len(MIGRATIONS) + 1)
            ]
            assert store.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert store.db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert store.db.execute("PRAGMA busy_timeout").fetchone()[0] > 0
            assert {row["name"] for row in store.db.execute("PRAGMA index_list(turns)")} >= {
                "turns_session_timestamp", "turns_sender", "turns_timestamp"
            }
            assert [row["name"] for row in store.db.execute(
                "PRAGMA index_info(session_participants_user)"
            )] == ["user_id", "session_id"]
            assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []
        finally:
            store.close()
    assert (data_dir / "maybee.db").is_file()


def test_upgrade_backfills_sessions_without_changing_turns(data_dir):
    data_dir.mkdir()
    timestamp = "2026-01-01T00:00:00+00:00"
    db = sqlite3.connect(data_dir / "maybee.db")
    with db:
        db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        db.execute("INSERT INTO schema_version VALUES (1)")
        for statement in MIGRATIONS[0]:
            db.execute(statement)
        db.executemany("INSERT INTO users VALUES (?, ?, '', ?, 0)",
                       [(user, user, timestamp) for user in ("ada", "ben")])
        db.executemany(
            """INSERT INTO turns VALUES (?, 'legacy', ?, ?, ?, 'curiosity', '{}',
                .15, .5, 0, '[]', ?, .5, '[]')""",
            [("first", "ben", "First turn", timestamp, timestamp),
             ("reply", "ada", "Reply", timestamp, timestamp)],
        )
        existing = db.execute("SELECT * FROM turns ORDER BY rowid").fetchall()
    db.close()

    store = SQLiteStore()
    try:
        assert [tuple(row) for row in store.db.execute("SELECT * FROM turns ORDER BY rowid")] == existing
        assert store.sessions_for("ada") == store.sessions_for("ben") == [{
            "session_id": "legacy", "created_by": None, "created_at": timestamp,
            "participants": ["ada", "ben"],
        }]
        assert [row["name"] for row in store.db.execute("PRAGMA index_info(turns_timestamp)")] == ["timestamp"]
        assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        store.close()


def test_upgrade_preserves_version_two_sessions_and_silent_invitations(data_dir):
    data_dir.mkdir()
    timestamp = "2026-11-29T00:00:00.000000+00:00"
    db = sqlite3.connect(data_dir / "maybee.db")
    with db:
        db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        db.execute("INSERT INTO schema_version VALUES (1), (2)")
        for statement in MIGRATIONS[0]:
            db.execute(statement)
        db.execute("CREATE INDEX turns_timestamp ON turns(timestamp)")
        db.execute("CREATE TABLE sessions (session_id TEXT PRIMARY KEY, created_by TEXT, created_at TEXT NOT NULL)")
        db.execute("""CREATE TABLE session_participants (
            session_id TEXT NOT NULL REFERENCES sessions(session_id),
            user_id TEXT NOT NULL, PRIMARY KEY(session_id, user_id))""")
        db.execute("INSERT INTO users VALUES ('ada', 'Ada', '', ?, 0)", (timestamp,))
        db.execute("INSERT INTO sessions VALUES ('chat', 'ada', ?), ('empty', NULL, ?)", (timestamp, timestamp))
        db.execute("INSERT INTO session_participants VALUES ('chat', 'ada'), ('chat', 'silent'), ('empty', 'silent')")
        db.execute("""INSERT INTO turns VALUES (
            'first', 'chat', 'ada', 'First turn', ?, 'curiosity', '{}', .15, .5, 0, '[]', ?, .5, '[]')""",
                   (timestamp, timestamp))
        previous = {table: db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                    for table in ("turns", "sessions", "session_participants")}
    db.close()

    store = SQLiteStore()
    try:
        for table, rows in previous.items():
            assert [tuple(row) for row in store.db.execute(f"SELECT * FROM {table} ORDER BY rowid")] == rows
        assert store.has_user("silent")
        assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        store.close()


def test_restart_preserves_turns_graphs_and_alerts():
    with TestClient(main.create_app()) as client:
        now = datetime.now(UTC)
        later = post_turn(client, "first", "I wonder what happened", now)
        earlier = post_turn(client, "second", "I hear you", now - timedelta(seconds=10))
        health = client.get("/api/health").json()
        users = client.get("/api/users").json()
        network = client.get("/api/graph/global?view=network").json()
        conversation = client.get("/api/graph/private").json()
        matches = client.get("/api/matches/first").json()
        assert health["turns"] == 42
        assert earlier["graph"] == conversation["elements"]
        assert [node["data"]["id"] for node in earlier["graph"]["nodes"]] == [
            earlier["telemetry"]["turn_id"], later["telemetry"]["turn_id"]
        ]
        assert {alert["user_id"] for alert in network["alerts"]} == {"u_mira"}

    fresh = main.create_app()
    with TestClient(fresh) as client:
        assert client.get("/api/health").json() == health
        assert client.get("/api/users").json() == users
        assert client.get("/api/graph/global?view=network").json() == network
        assert client.get("/api/graph/private").json() == conversation
        assert client.get("/api/matches/first").json() == matches
        seed_ids = [row["user_id"] for row in fresh.state.store.users() if row["is_seed"]]
        assert seed_ids == list(main.PERSONAS)
        assert [turn.turn_id for turn in fresh.state.graphs.sessions["private"]] == [
            earlier["telemetry"]["turn_id"], later["telemetry"]["turn_id"]
        ]


def test_seed_alerts_match_live_ingestion(monkeypatch):
    live_alerts = []

    def capture_live(graphs, workflow):
        original_seed(graphs, workflow)
        live_alerts.extend(graphs.alerts)

    original_seed = main.seed
    monkeypatch.setattr(main, "seed", capture_live)
    app = main.create_app()
    with TestClient(app):
        assert {alert.user_id for alert in live_alerts} == {"u_mira"}
        assert app.state.graphs.alerts == live_alerts
        with main.lock:
            main.rebuild(app)
        assert app.state.graphs.alerts == live_alerts


def test_seed_network_edges_match_live_ingestion(monkeypatch):
    live_edges = []

    def capture_live(graphs, workflow):
        original_seed(graphs, workflow)
        live_edges.extend(graphs.cytoscape("global", "network")["edges"])

    original_seed = main.seed
    monkeypatch.setattr(main, "seed", capture_live)
    app = main.create_app()
    with TestClient(app):
        assert live_edges
        assert app.state.graphs.cytoscape("global", "network")["edges"] == live_edges


def test_rebuild_bounds_backdated_retries(monkeypatch, caplog):
    app = main.create_app()
    with TestClient(app) as client:
        now = datetime.now(UTC)
        latest = post_turn(client, "first", "Latest", now)["telemetry"]["turn_id"]
        state = app.state
        original_refresh = main.GraphRepository.refresh_alerts
        writes = []
        passes = []

        def refresh_then_write(graphs):
            original_refresh(graphs)
            passes.append(graphs)
            if len(passes) <= 3:
                turn = state.encoder.encode("private", "second", f"Earlier {len(passes)}",
                                            now - timedelta(seconds=len(passes)), 0.75)
                with main.lock, state.store.db:
                    state.store.save_turn(turn)
                writes.append(turn.turn_id)

        monkeypatch.setattr(main.GraphRepository, "refresh_alerts", refresh_then_write)
        with caplog.at_level("INFO", logger=main.__name__):
            main.rebuild(app)
        assert len(passes) == 4
        assert state.graphs is passes[-1]
        assert sum("Retrying maybee rebuild" in record.message for record in caplog.records) == 3
        assert [turn.turn_id for turn in state.graphs.sessions["private"]] == [*reversed(writes), latest]


def test_retention_expires_old_empty_sessions_and_keeps_recent_ones(monkeypatch):
    monkeypatch.setenv("MAYBEE_RETENTION_DAYS", "0")
    app = main.create_app()
    with TestClient(app) as client:
        now = datetime.now(UTC)
        post_turn(client, "person", "expired", now - timedelta(days=91))
        post_turn(client, "person", "retained", now - timedelta(days=89))
        post_turn(client, "person", "last turn", now - timedelta(days=91), session_id="last-turn")
        assert client.get("/api/health").json()["turns"] == 43
        store = app.state.store
        with store.db:
            store.add_participant("default", "person")
            store.create_session("old-empty", "person", ("person",))
            store.create_session("recent-empty", "person", ("person",))
            store.create_session("abandoned", None, ())
            store.db.execute("""UPDATE sessions SET created_at = ?
                                WHERE session_id IN ('old-empty', 'last-turn', 'private')""",
                             (utc_text(now - timedelta(days=91)),))

    monkeypatch.setenv("MAYBEE_RETENTION_DAYS", "90")
    app = main.create_app()
    with TestClient(app) as client:
        assert client.get("/api/health").json()["turns"] == 41
        nodes = client.get("/api/graph/private").json()["elements"]["nodes"]
        assert [node["data"]["label"] for node in nodes] == ["retained"]
        for session_id in ("old-empty", "last-turn", "abandoned"):
            assert client.get(f"/api/graph/{session_id}").status_code == 404
        for session_id in ("recent-empty", "default"):
            assert client.get(f"/api/graph/{session_id}").status_code == 200
        store = app.state.store
        assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []
        with store.db:
            store.db.execute("UPDATE sessions SET created_at = ? WHERE session_id = 'recent-empty'",
                             (utc_text(now - timedelta(days=91)),))
        main.purge_expired(app, 90)
        assert {session["session_id"] for session in store.sessions_for("person")} == {"default", "private"}
        assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_health_and_writes_stay_responsive_during_rebuild(monkeypatch):
    app = main.create_app()
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as requests:
        post_turn(client, "private_user", "Delete this turn")
        started, resume = Event(), Event()
        original_refresh = main.GraphRepository.refresh_alerts
        finalized = []

        def slow_refresh(graphs):
            original_refresh(graphs)
            finalized.append(graphs)
            started.set()
            assert resume.wait(10)

        monkeypatch.setattr(main.GraphRepository, "refresh_alerts", slow_refresh)
        deletion = requests.submit(client.delete, "/api/users/private_user/data")
        try:
            assert started.wait(5)
            health = requests.submit(client.get, "/api/health").result(timeout=5)
            assert health.status_code == 200
            assert health.json()["store"] == "ok"
            backend = app.state.encoder.backend
            app.state.encoder.backend = "classifier"
            try:
                assert requests.submit(client.get, "/readyz").result(timeout=5).status_code == 200
            finally:
                app.state.encoder.backend = backend
            assert not deletion.done()
            tail = requests.submit(post_turn, client, "new_user", "Keep this turn").result(timeout=5)
        finally:
            resume.set()

        assert deletion.result(timeout=5).json() == {
            "turns_deleted": 1, "user_deleted": 1, "sessions_deleted": 1, "memberships_removed": 1,
        }
        assert finalized == [app.state.graphs]
        tail_id = tail["telemetry"]["turn_id"]
        assert [turn.turn_id for turn in app.state.graphs.sessions["private"]] == [tail_id]
        assert [turn.turn_id for turn in app.state.graphs.histories["new_user"]] == [tail_id]
        assert "new_user" in app.state.vectors.profile_ids


def test_delete_user_data_removes_all_repository_traces():
    deleted = "I wonder about the unreleased cobalt project"
    app = main.create_app()
    with TestClient(app) as client:
        post_turn(client, "other", "First")
        post_turn(client, "private_user", deleted)
        post_turn(client, "other", "Last")
        assert deleted in repr(vars(app.state.graphs))
        assert client.delete("/api/users/private_user/data").json() == {
            "turns_deleted": 1, "user_deleted": 1, "sessions_deleted": 1, "memberships_removed": 1,
        }
        graphs = app.state.graphs
        assert deleted not in repr(vars(graphs))
        assert deleted not in repr(list(graphs.conversation.nodes(data=True)))
        assert deleted not in repr(list(graphs.network.nodes(data=True)))
        assert "private_user" not in app.state.vectors.profile_ids
        assert all(cache.cache_info().currsize == 0 for cache in (style_mix, style_vector, embedding))
        assert client.get("/api/matches/private_user").status_code == 404
        assert client.delete("/api/users/private_user/data").json() == {
            "turns_deleted": 0, "user_deleted": 0, "sessions_deleted": 0, "memberships_removed": 0,
        }
        store = app.state.store
        memberships = len(store.sessions_for("u_mira"))
        assert memberships > 0
        assert client.delete("/api/users/u_mira/data").json() == {
            "turns_deleted": 8, "user_deleted": 0, "sessions_deleted": 1, "memberships_removed": memberships,
        }
        assert store.has_user("u_mira")
        assert not store.has_user_data("u_mira")
        assert store.sessions_for("u_mira") == []
        assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []

    fresh = main.create_app()
    with TestClient(fresh) as client:
        assert "u_mira" in fresh.state.graphs.network
        assert deleted not in repr(vars(fresh.state.graphs))
        assert [turn.text for turn in fresh.state.graphs.sessions["private"]] == ["First", "Last"]
        assert client.get("/api/health").json()["turns"] == 34


@pytest.mark.parametrize("failure", ["corrupt", "empty", "missing"])
def test_invalid_database_fails_startup(data_dir, failure):
    database = data_dir / "maybee.db"
    if failure == "missing":
        SQLiteStore().close()
        database.unlink()
    else:
        data_dir.mkdir()
        database.write_bytes(b"invalid database bytes" if failure == "corrupt" else b"")

    with pytest.raises(RuntimeError, match=r"Could not open maybee database at .*maybee\.db"):
        with TestClient(main.create_app()):
            pytest.fail("Startup accepted an invalid database")

    if failure == "missing":
        assert not database.exists()


def test_seed_users_without_turns_can_request_matches():
    with TestClient(main.create_app()) as client:
        for user in main.PERSONAS:
            result = client.delete(f"/api/users/{user}/data")
            assert result.json()["user_deleted"] == 0
        assert client.get("/api/health").json()["turns"] == 0
        assert client.get("/api/matches/u_ada").json() == {
            "user_id": "u_ada", "matches": [], "excluded": [], "alerts": []
        }

    with TestClient(main.create_app()) as client:
        assert client.get("/api/health").json()["turns"] == 0
