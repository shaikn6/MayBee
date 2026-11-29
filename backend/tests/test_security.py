import json
import logging
import re
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.schemas import Alert
from app.settings import Principal

import app.main as main

ADA = "a" * 24
ADMIN = "b" * 24
BEN = "c" * 24
CLEO = "d" * 24
BEN_HEADERS = {"X-API-Key": BEN}
CLEO_HEADERS = {"X-API-Key": CLEO}
ADA_HEADERS = {"X-API-Key": ADA}
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN}"}
MESSAGE = {"session_id": "private", "sender_id": "u_ada", "text": "A private turn"}


@pytest.fixture
def prod(monkeypatch):
    monkeypatch.setenv("MAYBEE_ENV", "prod")
    monkeypatch.setenv("MAYBEE_API_KEYS", f"{ADA}:u_ada,{ADMIN}:u_ben:admin,{BEN}:u_ben,{CLEO}:u_cleo")
    monkeypatch.delenv("MAYBEE_CORS_ORIGINS", raising=False)


@pytest.mark.parametrize(("keys", "error"), [
    ("", "required in prod"),
    ("short:u_ada", "at least 24 characters"),
    (f"{ADA}:u_ada:superuser", "Malformed"),
    (f"{ADA}:bad id", "Malformed"),
    (f"{ADA}:u_ada,{ADA}:u_ben", "duplicate"),
])
def test_production_configuration(prod, monkeypatch, keys, error):
    monkeypatch.setenv("MAYBEE_API_KEYS", keys)
    with pytest.raises(ValueError, match=error):
        main.create_app()


def create_session(client, headers=ADA_HEADERS, with_user="u_ben"):
    response = client.post("/api/sessions", headers=headers, json={"with_user": with_user})
    assert response.status_code == 201
    return response.json()["session_id"]


def test_two_party_session(prod, monkeypatch):
    sizes = []
    token_urlsafe = main.secrets.token_urlsafe

    def generate(size):
        sizes.append(size)
        return token_urlsafe(size)

    monkeypatch.setattr(main.secrets, "token_urlsafe", generate)
    with TestClient(main.create_app()) as client:
        session_id = create_session(client)
        other_id = create_session(client)
        assert re.fullmatch(main.ID_PATTERN, session_id)
        assert re.fullmatch(r"[A-Za-z0-9_-]{16}", session_id)
        assert session_id != other_id
        assert sizes == [12, 12]
        url = f"/api/graph/{session_id}"
        assert client.get(url, headers=BEN_HEADERS).json()["elements"] == {"nodes": [], "edges": []}
        assert client.get(url, headers=CLEO_HEADERS).status_code == 403

        for headers, user in ((ADA_HEADERS, "u_ada"), (BEN_HEADERS, "u_ben")):
            listed = client.get("/api/sessions", headers=headers).json()
            session = next(item for item in listed if item["session_id"] == session_id)
            assert session["created_by"] == "u_ada"
            assert session["participants"] == ["u_ada", "u_ben"]
            assert any(item["session_id"] == "u_ada-u_ben" for item in listed)
            response = client.post("/api/chat/analyze", headers=headers,
                                   json={**MESSAGE, "sender_id": user, "session_id": session_id})
            assert response.status_code == 200
            assert response.json()["telemetry"]["sender_id"] == user

        for headers in (ADA_HEADERS, BEN_HEADERS):
            assert len(client.get(url, headers=headers).json()["elements"]["nodes"]) == 2
        assert client.get(url, headers=CLEO_HEADERS).status_code == 403
        assert session_id not in {item["session_id"] for item in
                                  client.get("/api/sessions", headers=CLEO_HEADERS).json()}
        message = {**MESSAGE, "session_id": session_id, "sender_id": "u_cleo"}
        assert client.post("/api/chat/analyze", headers=CLEO_HEADERS, json=message).status_code == 403
        for headers, sender in ((ADA_HEADERS, "u_ada"), (ADMIN_HEADERS, "u_ben")):
            assert client.get("/api/graph/made-up", headers=headers).status_code == 404
            assert client.post("/api/chat/analyze", headers=headers,
                               json={**MESSAGE, "session_id": "made-up", "sender_id": sender}).status_code == 404
        assert client.post("/api/sessions", headers=ADA_HEADERS, json={"with_user": "u_ada"}).status_code == 422
        assert client.post("/api/sessions", headers=ADA_HEADERS, json={"with_user": "missing"}).status_code == 404

    with TestClient(main.create_app()) as client:
        assert len(client.get(url, headers=BEN_HEADERS).json()["elements"]["nodes"]) == 2


def test_erase_silent_invitee_revokes_access_and_last_member_erases_session(prod, monkeypatch):
    creator_key, silent_key = "e" * 24, "f" * 24
    monkeypatch.setenv("MAYBEE_API_KEYS", f"{ADMIN}:u_ben:admin,{creator_key}:creator:admin,{silent_key}:silent")
    creator_headers = {"X-API-Key": creator_key}
    silent_headers = {"X-API-Key": silent_key}
    app = main.create_app()
    with TestClient(app) as client:
        session_id = create_session(client, creator_headers, "silent")
        graph_url = f"/api/graph/{session_id}"
        assert client.get(graph_url, headers=silent_headers).status_code == 200
        assert app.state.store.has_user("silent")
        assert app.state.store.db.execute("PRAGMA foreign_key_check").fetchall() == []
        response = client.delete("/api/users/silent/data", headers=silent_headers)
        assert response.status_code == 200
        assert response.json() == {
            "turns_deleted": 0, "user_deleted": 1, "sessions_deleted": 0, "memberships_removed": 1,
        }
        [session] = client.get("/api/sessions", headers=creator_headers).json()
        assert session["participants"] == ["creator"]
        assert app.state.store.db.execute("PRAGMA foreign_key_check").fetchall() == []

    app = main.create_app()
    with TestClient(app) as client:
        assert client.get("/api/me", headers=silent_headers).json()["user_id"] == "silent"
        assert client.get("/api/sessions", headers=silent_headers).json() == []
        assert client.get(graph_url, headers=silent_headers).status_code == 403
        shared_id = create_session(client, creator_headers, "u_ben")
        assert client.post("/api/chat/analyze", headers=ADMIN_HEADERS,
                           json={**MESSAGE, "session_id": session_id}).status_code == 200
        assert session_id in app.state.graphs.sessions
        response = client.delete("/api/users/creator/data", headers=creator_headers)
        assert response.json() == {
            "turns_deleted": 1, "user_deleted": 1, "sessions_deleted": 1, "memberships_removed": 2,
        }
        assert client.get(graph_url, headers=ADMIN_HEADERS).status_code == 404
        assert session_id not in app.state.graphs.sessions
        shared = next(session for session in client.get("/api/sessions", headers=ADMIN_HEADERS).json()
                      if session["session_id"] == shared_id)
        assert shared["created_by"] is None
        assert shared["participants"] == ["u_ben"]
        assert app.state.store.db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_visible_user_ids_applies_matcher_flags(prod, monkeypatch):
    app = main.create_app()
    with TestClient(app):
        state = app.state
        caller = Principal("u_ada", False)
        vulnerable = Principal("u_cleo", False)
        assert main.visible_user_ids(state, Principal("u_ada", True)) is None
        assert main.visible_user_ids(state, Principal("new_user", False)) == {"new_user"}
        assert main.visible_user_ids(state, caller) == set(main.PERSONAS) - {"u_mira"}

        state.graphs.alerts.append(Alert(type="velocity_quarantine", user_id="u_ben", target_id="u_ada",
                                         severity=1, evidence="test", detail="test"))
        monkeypatch.setattr(state.graphs, "intent_profile",
                            lambda user: {"vulnerability": 1 if user == vulnerable.user_id else 0})
        assert main.visible_user_ids(state, caller) == set(main.PERSONAS) - {"u_mira"}
        assert main.visible_user_ids(state, vulnerable) == set(main.PERSONAS) - {"u_mira", "u_ben"}
        assert "u_mira" in main.visible_user_ids(state, Principal("u_mira", False))


def test_invite_requires_visibility_without_exposing_existence(prod):
    with TestClient(main.create_app()) as client:
        def invite(target):
            return client.post("/api/sessions", headers=ADA_HEADERS, json={"with_user": target})

        unknown = invite("missing")
        hidden = invite("u_mira")
        assert hidden.status_code == unknown.status_code == 404
        assert hidden.content == unknown.content
        assert invite("u_ben").status_code == 201
        users = client.get("/api/users", headers=ADA_HEADERS).json()
        assert "u_mira" not in {user["user_id"] for user in users}


def test_network_is_scoped_to_caller_and_matches(prod):
    with TestClient(main.create_app()) as client:
        matches = client.get("/api/matches/u_ada", headers=ADA_HEADERS).json()["matches"]
        visible = {"u_ada", *(match["user_id"] for match in matches)}
        url = "/api/graph/global?view=network"
        network = client.get(url, headers=ADA_HEADERS).json()
        admin = client.get(url, headers=ADMIN_HEADERS).json()
        nodes = [node["data"] for node in network["elements"]["nodes"]]
        assert {node["id"] for node in nodes} == visible
        assert all("flagged" not in node for node in nodes)
        assert network["alerts"] == []
        assert network["elements"]["edges"] == [
            edge for edge in admin["elements"]["edges"]
            if {edge["data"]["source"], edge["data"]["target"]} <= visible
        ]
        admin_nodes = {node["data"]["id"]: node["data"] for node in admin["elements"]["nodes"]}
        assert set(admin_nodes) == set(main.PERSONAS)
        assert "u_mira" not in visible
        assert admin_nodes["u_mira"]["flagged"] is True
        assert admin["alerts"]


def test_network_includes_caller_without_turns(prod, monkeypatch):
    key = "e" * 24
    monkeypatch.setenv("MAYBEE_API_KEYS", f"{key}:new_user")
    with TestClient(main.create_app()) as client:
        response = client.get("/api/graph/global?view=network", headers={"X-API-Key": key})
        assert response.status_code == 200
        network = response.json()
        assert network["alerts"] == network["elements"]["edges"] == []
        [node] = network["elements"]["nodes"]
        assert node["data"]["id"] == "new_user"
        assert "flagged" not in node["data"]


def test_prod_scope_and_metrics(prod):
    with TestClient(main.create_app()) as client:
        response = client.get("/api/me")
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert response.json() == {"error": "unauthorized"}
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/api/me", headers=ADA_HEADERS).json() == {
            "user_id": "u_ada", "admin": False, "dev": False,
        }
        assert client.post("/api/chat/analyze", headers=ADA_HEADERS,
                           json={**MESSAGE, "sender_id": "u_ben"}).status_code == 403

        private = create_session(client, CLEO_HEADERS, "u_dev")
        private_message = {**MESSAGE, "session_id": private}
        result = client.post("/api/chat/analyze", headers=ADMIN_HEADERS, json=private_message).json()
        assert result["telemetry"]["sender_id"] == "u_ben"
        assert client.get(f"/api/graph/{private}", headers=ADA_HEADERS).status_code == 403
        assert client.post("/api/chat/analyze", headers=ADA_HEADERS, json=private_message).status_code == 403
        assert client.get(f"/api/graph/{private}", headers=ADMIN_HEADERS).status_code == 200
        assert client.get("/api/matches/u_ben", headers=ADA_HEADERS).status_code == 403
        assert client.get("/api/matches/u_ada", headers=ADA_HEADERS).status_code == 200
        assert client.get("/api/matches/u_ada", headers=ADMIN_HEADERS).status_code == 200
        network = client.get("/api/graph/global?view=network", headers=ADA_HEADERS)
        assert network.status_code == 200 and MESSAGE["text"] not in network.text
        assert client.delete("/api/users/u_ben/data", headers=ADA_HEADERS).status_code == 403
        assert client.delete("/api/users/u_ben/data", headers=ADMIN_HEADERS).status_code == 200
        own_session = create_session(client, with_user="u_cleo")
        assert client.post("/api/chat/analyze", headers=ADA_HEADERS,
                           json={**MESSAGE, "session_id": own_session}).status_code == 200
        assert client.get(f"/api/graph/{own_session}", headers=ADA_HEADERS).status_code == 200
        assert client.delete("/api/users/u_ada/data", headers=ADA_HEADERS).status_code == 200
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=ADA_HEADERS).status_code == 403
        metrics = client.get("/metrics", headers=ADMIN_HEADERS)
        assert metrics.status_code == 200
        assert "maybee_analyze_total 2.0" in metrics.text
        assert 'route="/api/graph/{session_id}",status="403"' in metrics.text
        assert "maybee_store_turns " in metrics.text


def test_user_bio_visibility(prod):
    with TestClient(main.create_app()) as client:
        response = client.get("/api/users", headers=ADA_HEADERS)
        assert response.status_code == 200
        users = {user["user_id"]: user for user in response.json()}
        assert users["u_ada"]["bio"] == main.PERSONAS["u_ada"][1]
        assert "u_ben" in users
        for user_id, user in users.items():
            if user_id != "u_ada":
                assert set(user) == {"user_id", "name", "color", "flagged"}

        response = client.get("/api/users", headers=ADMIN_HEADERS)
        assert response.status_code == 200
        assert {user["user_id"]: user["bio"] for user in response.json()} == {
            user_id: bio for user_id, (_, bio, _) in main.PERSONAS.items()
        }


def test_malformed_json_returns_generic_error(prod):
    with TestClient(main.create_app()) as client:
        response = client.post("/api/chat/analyze", content='{"text": "private message",',
                               headers={**ADA_HEADERS, "Content-Type": "application/json"})
        assert response.status_code == 422
        assert response.json() == {"error": "invalid_input"}


def test_websocket_handshake_and_frames(prod):
    with TestClient(main.create_app()) as client:
        with pytest.raises(WebSocketDisconnect) as caught:
            with client.websocket_connect("/ws/chat/private"):
                pytest.fail("Unauthenticated WebSocket accepted")
        assert caught.value.code == 1008

        with pytest.raises(WebSocketDisconnect) as caught:
            with client.websocket_connect("/ws/chat/bad%20id", headers=ADA_HEADERS):
                pytest.fail("WebSocket accepted an invalid session ID")
        assert caught.value.code == 1008

        session = create_session(client)
        message = {**MESSAGE, "session_id": session}
        with client.websocket_connect(f"/ws/chat/{session}", headers=ADA_HEADERS) as socket:
            socket.send_text("not JSON")
            assert socket.receive_json() == {"error": "invalid_input"}
            socket.send_bytes(b"binary")
            assert socket.receive_json() == {"error": "invalid_input"}
            socket.send_text("x" * 16385)
            assert socket.receive_json() == {"error": "body_too_large"}
            socket.send_json({**message, "sender_id": "u_ben"})
            assert socket.receive_json() == {"error": "forbidden"}
            socket.send_json(message)
            assert socket.receive_json()["telemetry"]["sender_id"] == "u_ada"


def test_rate_limit_window_and_independent_budgets(prod, monkeypatch):
    monkeypatch.setenv("MAYBEE_RATE_ANALYZE_PER_MIN", "1")
    now = 100
    with TestClient(main.create_app(clock=lambda: now)) as client:
        message = {**MESSAGE, "session_id": create_session(client)}
        url = "/api/chat/analyze"
        assert client.post(url, headers=ADA_HEADERS, json=message).status_code == 200
        assert client.get("/api/me", headers=ADA_HEADERS).status_code == 200
        assert client.post(url, headers=ADMIN_HEADERS, json=message).status_code == 200
        now += 59
        retry = client.post(url, headers=ADA_HEADERS, json=message)
        assert retry.status_code == 429
        assert retry.headers["Retry-After"] == "1"
        now += 1
        assert client.post(url, headers=ADA_HEADERS, json=message).status_code == 200


def test_body_and_id_limits(prod):
    with TestClient(main.create_app()) as client:
        url = "/api/chat/analyze"
        assert client.post(url, headers=ADA_HEADERS, content=b"x" * 16385).status_code == 413
        assert client.post(url, headers=ADA_HEADERS, content=iter([b"x" * 10000, b"y" * 7000])).status_code == 413
        for field in ("sender_id", "session_id"):
            assert client.post(url, headers=ADA_HEADERS,
                               json={**MESSAGE, field: "bad id"}).json() == {"error": "invalid_input"}
        assert client.get("/api/graph/bad%20id", headers=ADA_HEADERS).status_code == 422
        assert client.get("/api/matches/bad%20id", headers=ADA_HEADERS).status_code == 422
        assert client.delete("/api/users/bad%20id/data", headers=ADA_HEADERS).status_code == 422


def test_headers_errors_logs_and_spa(prod, monkeypatch, tmp_path, caplog):
    static = tmp_path / "dist"
    static.mkdir()
    (static / "index.html").write_text("SPA index")
    monkeypatch.setenv("MAYBEE_STATIC_DIR", str(static))
    monkeypatch.setenv("MAYBEE_CORS_ORIGINS", "https://ui.example")
    marker = "UNIQUE_PRIVATE_MESSAGE_cab439"
    app = main.create_app()

    with TestClient(app) as client:
        assert client.get("/").text == "SPA index"
        assert client.get("/api/unknown").status_code == 404
        assert client.get("/client/route").text == "SPA index"
        assert client.get("/missing.js").status_code == 404
        for path in ("/docs", "/openapi.json", "/redoc", "/api/unknown"):
            assert client.get(path, headers=ADA_HEADERS).status_code == 404
        request_id = str(uuid4())
        headers = {**ADA_HEADERS, "X-Request-ID": request_id, "Origin": "https://ui.example"}
        response = client.post("/api/chat/analyze", headers=headers, json={**MESSAGE, "session_id": create_session(client), "text": marker})
        assert response.status_code == 200
        assert response.headers["X-Request-ID"] == request_id
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "no-referrer"
        assert "microphone=()" in response.headers["Permissions-Policy"]
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["Access-Control-Allow-Origin"] == "https://ui.example"
        assert "Access-Control-Allow-Origin" not in client.get(
            "/api/me", headers={**ADA_HEADERS, "Origin": "https://other.example"}).headers

        def fail(*args):
            raise RuntimeError(marker)

        monkeypatch.setattr(main, "analyze", fail)
        response = client.post("/api/chat/analyze", headers=headers, json=MESSAGE)
        assert response.status_code == 500
        assert response.headers["Access-Control-Allow-Origin"] == "https://ui.example"
        assert response.json() == {"error": "internal_error", "request_id": request_id}
        assert response.headers["X-Request-ID"] == request_id
        assert marker not in response.text
        assert marker not in caplog.text

    records = [json.loads(record.getMessage()) for record in caplog.records if record.name == "maybee.requests"]
    assert any(record["route"] == "/api/chat/analyze" and record["status"] == 200
               and record["request_id"] == request_id and record["user_id"] != "u_ada" for record in records)


def test_probes_in_prod(prod):
    app = main.create_app()
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 503
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 503
        app.state.encoder.backend = "classifier"
        app.state.rebuilding = True
        assert client.get("/readyz").status_code == 503
        app.state.rebuilding = False
        assert client.get("/readyz").status_code == 200


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_prod_metrics_require_admin_on_loopback(prod, host):
    with TestClient(main.create_app(), client=(host, 12345)) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=ADA_HEADERS).status_code == 403
        assert client.get("/metrics", headers=ADMIN_HEADERS).status_code == 200


def test_dev_metrics_allow_unauthenticated_access():
    with TestClient(main.create_app()) as client:
        assert client.get("/metrics").status_code == 200
