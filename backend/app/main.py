import logging
import secrets
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from threading import Lock, RLock, Thread
from time import monotonic, perf_counter
from typing import Literal

from anyio import create_task_group, sleep
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError, WebSocketRequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles

from app.agents.workflow import build_workflows, candidate_exclusions, ingest_turn
from app.schemas import ChatMessage, CreateSession, ResourceID
from app.security import (
    ERRORS,
    Metrics,
    RateLimiter,
    RequestControls,
    RequestTelemetry,
    authenticate,
    cors_options,
    error_response,
    is_api,
    rate_limit,
    require_user,
)
from app.seed import PERSONAS, SEED_URGENCY, seed
from app.services.chromatic_encoder import ChromaticEncoder
from app.services.graphify import (
    GraphRepository,
    placeholder_user,
    style_mix,
    style_vector,
)
from app.services.subtext import MlxSubtext, build_subtext_writer
from app.services.vectors import VectorRepository, embedding
from app.settings import ID_PATTERN as ID_PATTERN
from app.settings import Settings
from app.storage import ERASE_COUNTS, SQLiteStore, retention_cutoff

lock = RLock()
logger = logging.getLogger(__name__)
router = APIRouter()


def rebuild(app):
    # The live write path uses this for out-of-order dev turns and ingestion recovery.
    app.state.rebuilding = True
    try:
        _rebuild(app)
    finally:
        app.state.rebuilding = False


def update_store_metrics(state):
    state.metrics.turns.set(state.store.count_turns())
    for kind in ("asymmetric_mirroring", "velocity_quarantine"):
        state.metrics.alerts.labels(kind).set(sum(alert.type == kind for alert in state.graphs.alerts))


def restore_users(graphs, users):
    for user in users:
        intent = PERSONAS[user["user_id"]][2] if user["is_seed"] else "curiosity"
        graphs.ensure_user(user["user_id"], user["name"], user["bio"], intent,
                           urgency=SEED_URGENCY if user["is_seed"] else 0)


def _rebuild(app, *, cutoff=None, excluded_user=None, mutate=None):
    started = perf_counter()
    state = app.state
    store = state.store
    for attempt in range(4):
        final_pass = attempt == 3
        with (lock if final_pass else nullcontext()):
            graphs = GraphRepository()
            vectors = VectorRepository()
            latest = None
            published = False
            try:
                with store.snapshot() as snapshot:
                    watermark = store.turn_watermark(snapshot)
                    restore_users(graphs, store.users(snapshot, excluded_user=excluded_user))
                    for turn, style in store.turns(snapshot, cutoff=cutoff, excluded_user=excluded_user):
                        ingest_turn(graphs, vectors, turn, style, replay=True)
                        latest = turn.timestamp

                graphs.finish_replay()
                graphs.refresh_alerts()
                for user_id in graphs.histories:
                    vectors.save_profile(user_id, graphs.intent_profile(user_id))
                maybe, maybee = build_workflows(state.encoder, graphs, vectors,
                                               record=lambda turn: record_turn(app, turn),
                                               current_graphs=lambda: state.graphs)

                with (nullcontext() if final_pass else lock):
                    tail = list(store.turns(after=watermark, cutoff=cutoff, excluded_user=excluded_user))
                    if tail and latest is not None and tail[0][0].timestamp < latest:
                        logger.info("Retrying maybee rebuild after a backdated turn (%d/3)", attempt + 1)
                        continue
                    for turn, style in tail:
                        ingest_turn(graphs, vectors, turn, style)
                        latest = turn.timestamp

                    # Commit the removal only once its replacement state is ready to publish.
                    with store.db:
                        result = mutate() if mutate is not None else None
                        if state.settings.env == "dev" and mutate is not None:
                            store.create_session("default", None, ())
                    previous = state.vectors
                    state.graphs, state.vectors = graphs, vectors
                    state.maybe, state.maybee, state.latest = maybe, maybee, latest
                    published = True
                    if previous is not None:
                        previous.client.close()
                    for cache in (style_vector, style_mix, embedding):
                        cache.cache_clear()
                logger.info("Rebuilt maybee derived state in %.3f seconds", perf_counter() - started)
                return result
            finally:
                if not published:
                    vectors.client.close()


def rebuild_and_checkpoint(app, *, cutoff=None, excluded_user=None, mutate=None, checkpoint=True):
    result = _rebuild(app, cutoff=cutoff, excluded_user=excluded_user, mutate=mutate)
    if checkpoint:
        app.state.store.checkpoint()
    return result


def record_turn(app, turn):
    state = app.state
    with state.store.db:
        state.store.save_turn(turn)
        if state.settings.env == "dev":
            state.store.create_session(turn.session_id, None, ())
            state.store.add_participant(turn.session_id, turn.sender_id)

    if state.latest is not None and turn.timestamp < state.latest:
        rebuild(app)
        return

    try:
        ingest_turn(state.graphs, state.vectors, turn)
    except Exception:
        rebuild(app)
        raise
    state.latest = turn.timestamp


def seed_if_empty(state):
    store = state.store
    with store.db:
        store.db.execute("BEGIN IMMEDIATE")
        if next(store.users(), None) is not None:
            return
        graphs = GraphRepository()
        vectors = VectorRepository()
        try:
            for user, (name, bio, _) in PERSONAS.items():
                store.save_user(user, name, bio, is_seed=True)

            def record(turn):
                store.save_turn(turn)
                ingest_turn(graphs, vectors, turn)

            maybe, _ = build_workflows(state.encoder, graphs, vectors, record=record)
            seed(graphs, maybe)
            for session_id, turns in graphs.sessions.items():
                store.create_session(session_id, turns[0].sender_id, {turn.sender_id for turn in turns})
        finally:
            vectors.client.close()


def expire_sessions(store, cutoff):
    counts = store.expire(cutoff)
    logger.info("Retention deleted %d turns and %d sessions", counts["turns_deleted"], counts["sessions_deleted"])
    return counts


def purge_expired(app, days):
    store = app.state.store
    with app.state.maintenance_lock:
        cutoff = retention_cutoff(days)
        with lock:
            expired = store.has_expired_data(cutoff)
        if expired:
            rebuild_and_checkpoint(app, cutoff=cutoff,
                                   mutate=lambda: expire_sessions(store, cutoff))


async def retention_loop(app, days):
    while True:
        await sleep(6 * 60 * 60)
        try:
            await run_in_threadpool(purge_expired, app, days)
        except Exception:
            logger.error("Could not purge expired maybee chat data")


@asynccontextmanager
async def lifespan(app):
    state = app.state
    days = state.settings.retention_days
    state.store = SQLiteStore(state.settings.data_dir)
    state.vectors = None
    try:
        state.encoder = ChromaticEncoder()
        writer = state.subtext_writer = build_subtext_writer()
        seed_if_empty(state)
        if state.settings.env == "dev" and not days:
            with state.store.db:
                state.store.create_session("default", None, ())
        cutoff = retention_cutoff(days) if days else None
        rebuild_and_checkpoint(
            app, cutoff=cutoff, checkpoint=bool(days),
            mutate=(lambda: expire_sessions(state.store, cutoff)) if days else None,
        )
        if isinstance(writer, MlxSubtext):
            Thread(target=writer.warm, daemon=True).start()
        async with create_task_group() as tasks:
            if days:
                tasks.start_soon(retention_loop, app, days)
            try:
                state.initialized = True
                yield
            finally:
                state.initialized = False
                tasks.cancel_scope.cancel()
    finally:
        with lock:
            if state.vectors is not None:
                state.vectors.client.close()
            state.store.close()


def check_owner(principal, user_id):
    if not principal.admin and principal.user_id != user_id:
        raise HTTPException(403)


def visible_user_ids(state, principal):
    if principal.admin:
        return None
    caller = principal.user_id
    graphs = state.graphs
    if caller not in graphs.network:
        return {caller}
    exclusions = candidate_exclusions(graphs, graphs.intent_profile(caller))
    return {caller, *(user for user in graphs.histories if user not in exclusions)}


def scoped_alerts(principal, alerts):
    return [alert for alert in alerts
            if principal.admin or principal.user_id in (alert.user_id, alert.target_id)]


def require_session(state, principal, session_id):
    allowed = state.store.is_member(principal, session_id)
    if allowed is None:
        raise HTTPException(404)
    if not allowed:
        raise HTTPException(403)


def analyze(app, message, principal):
    with lock:
        app_state = app.state
        if app_state.settings.env == "prod":
            check_owner(principal, message.sender_id)
            require_session(app_state, principal, message.session_id)
            # Untrusted timestamps could repeatedly force a full replay or evade retention.
            message = message.model_copy(update={"sender_id": principal.user_id, "timestamp": None})
        state = app_state.maybe.invoke({"message": message})
        writer = app_state.subtext_writer
    telemetry = state["telemetry"]
    subtext = writer.write(telemetry, state["context"])
    subtext.mirroring_warning = state["mirroring_warning"]
    app_state.metrics.analyze.inc()
    return {"telemetry": telemetry, "subtext": subtext, "graph": state["graph"]}


@router.post("/api/chat/analyze")
def analyze_message(request: Request, message: ChatMessage):
    return analyze(request.app, message, require_user(request))


@router.get("/api/me")
def me(request: Request):
    principal = require_user(request)
    return {**asdict(principal), "dev": request.app.state.settings.env == "dev"}


@router.post("/api/sessions", status_code=201)
def create_session(request: Request, body: CreateSession):
    principal = require_user(request)
    if body.with_user == principal.user_id:
        raise HTTPException(422)
    state = request.app.state
    with lock, state.store.db:
        visible = visible_user_ids(state, principal)
        if visible is None:
            allowed = state.store.has_user(body.with_user) or any(
                user.user_id == body.with_user for _, user in state.settings.keys
            )
        else:
            allowed = body.with_user in visible
        if not allowed:
            raise HTTPException(404)
        for user_id in (principal.user_id, body.with_user):
            state.store.save_user(user_id, user_id)
        while True:
            session_id = secrets.token_urlsafe(12)
            if state.store.create_session(session_id, principal.user_id, (principal.user_id, body.with_user)):
                return {"session_id": session_id}


@router.get("/api/sessions")
def list_sessions(request: Request):
    principal = require_user(request)
    with lock:
        return request.app.state.store.sessions_for(principal.user_id)


@router.get("/api/graph/{session_id}")
def graph(request: Request, session_id: ResourceID, view: Literal["conversation", "network"] = "conversation"):
    principal = require_user(request)
    with lock:
        state = request.app.state
        graphs = state.graphs
        if (view, session_id) != ("network", "global"):
            require_session(state, principal, session_id)
        visible_users = visible_user_ids(state, principal) if view == "network" else None
        alerts = [] if visible_users is not None else scoped_alerts(principal, graphs.alerts)
        result = dict(view=view, elements=graphs.cytoscape(session_id, view, visible_users), alerts=alerts)
        if view == "conversation":
            result["symmetry"] = graphs.symmetry(session_id)
        return result


@router.get("/api/matches/{user_id}")
def matches(request: Request, user_id: ResourceID):
    principal = require_user(request)
    check_owner(principal, user_id)
    with lock:
        state = request.app.state
        if user_id not in state.graphs.network:
            if principal.admin and principal.user_id != user_id:
                raise HTTPException(404)
            return {"user_id": user_id, "matches": [], "excluded": [], "alerts": []}
        result = state.maybee.invoke({"user_id": user_id})["result"]
        return {**result, "alerts": scoped_alerts(principal, result["alerts"])}


@router.get("/api/users")
def users(request: Request):
    principal = require_user(request)
    with lock:
        state = request.app.state
        graphs = state.graphs
        visible = visible_user_ids(state, principal)
        result = []
        for user_id, data in graphs.network.nodes(data=True):
            if visible is None or user_id == principal.user_id:
                profile = data
            elif user_id in visible:
                profile = {field: data[field] for field in ("name", "color")}
            else:
                continue
            result.append(dict(user_id=user_id, **profile, flagged=graphs.flagged(user_id)))
        if state.settings.env == "prod" and principal.user_id not in graphs.network:
            result.append(dict(user_id=principal.user_id, **placeholder_user(principal.user_id), flagged=False))
        return result


def require_delete_permission(request: Request, user_id: ResourceID):
    check_owner(require_user(request), user_id)


@router.delete("/api/users/{user_id}/data", dependencies=[Depends(require_delete_permission)])
def delete_user_data(request: Request, user_id: ResourceID):
    app = request.app
    store = app.state.store
    with app.state.maintenance_lock:
        with lock:
            if not store.has_user_data(user_id):
                return ERASE_COUNTS.copy()
        return rebuild_and_checkpoint(app, excluded_user=user_id,
                                      mutate=lambda: store.erase(user_id))


@router.get("/api/health")
def health(request: Request):
    principal = getattr(request.state, "principal", None)
    if principal is None or not principal.admin:
        return {"status": "ok"}
    with lock:
        state = request.app.state
        writer = state.subtext_writer
        return {"status": "ok", "llm": "mock", "encoder": state.encoder.backend,
                "subtext": writer.backend, "subtext_fallbacks": writer.fallbacks,
                "subtext_ready": writer.ready, "store": "ok", "turns": state.store.count_turns()}


@router.get("/healthz")
def live():
    return {"status": "ok"}


@router.get("/readyz")
def ready(request: Request):
    state = request.app.state
    if state.initialized and not state.rebuilding and state.encoder.backend == "classifier":
        if lock.acquire(blocking=False):
            try:
                state.store.db.execute("SELECT 1 FROM turns LIMIT 1").fetchone()
                return {"status": "ok"}
            except Exception:
                pass
            finally:
                lock.release()
    return error_response(503)


@router.get("/metrics")
def metrics(request: Request):
    state = request.app.state
    if state.settings.env == "prod" and not require_user(request).admin:
        raise HTTPException(403)
    if state.initialized:
        with lock:
            update_store_metrics(state)
            state.metrics.fallbacks.set(state.subtext_writer.fallbacks)
    return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@router.websocket("/ws/chat/{session_id}")
async def chat(socket: WebSocket, session_id: ResourceID):
    authenticate(socket)
    try:
        rate_limit(socket, "read")
        principal = require_user(socket)
    except HTTPException:
        await socket.close(code=1008)
        return
    await socket.accept()
    while True:
        frame = await socket.receive()
        if frame["type"] == "websocket.disconnect":
            return
        try:
            rate_limit(socket, "analyze")
            payload = frame.get("text")
            data = payload.encode() if payload is not None else frame["bytes"]
            if len(data) > socket.app.state.settings.max_body_bytes:
                raise HTTPException(413)
            if payload is None:
                raise HTTPException(422)
            message = ChatMessage.model_validate_json(payload)
            if message.session_id != session_id:
                raise HTTPException(422)
            result = await run_in_threadpool(analyze, socket.app, message, principal)
            await socket.send_json(jsonable_encoder(result))
        except ValidationError:
            await socket.send_json({"error": "invalid_input"})
        except HTTPException as error:
            await socket.send_json({
                "error": ERRORS.get(error.status_code, "request_failed"),
                **({"retry_after": int(error.headers["Retry-After"])} if error.status_code == 429 and error.headers is not None else {}),
            })
        except Exception:
            await socket.send_json({"error": "internal_error"})
            await socket.close(code=1011)
            return


class SPAFiles(StaticFiles):
    async def get_response(self, path, scope):
        url = scope["path"]
        if is_api(url) or url.split("/")[1] in {"ws", "metrics", "readyz", "healthz", "docs", "redoc", "openapi.json"}:
            return error_response(404)
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as error:
            if error.status_code == 404 and scope["method"] in {"GET", "HEAD"} and "." not in path.rsplit("/", 1)[-1]:
                index = self.directory / "index.html"
                if index.is_file():
                    return FileResponse(index)
            raise


def create_app(*, clock=monotonic):
    settings = Settings.from_env()
    dev = settings.env == "dev"
    app = FastAPI(lifespan=lifespan, docs_url="/docs" if dev else None,
                  redoc_url="/redoc" if dev else None, openapi_url="/openapi.json" if dev else None,
                  swagger_ui_oauth2_redirect_url="/docs/oauth2-redirect" if dev else None)
    app.router.redirect_slashes = False
    app.state.settings = settings
    app.state.metrics = Metrics()
    app.state.maintenance_lock = Lock()
    app.state.limiter = RateLimiter(clock)
    app.state.initialized = app.state.rebuilding = False
    logging.basicConfig(format="%(message)s")
    logging.getLogger("maybee.requests").setLevel(settings.log_level)
    logging.getLogger("uvicorn.access").disabled = True

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, error):
        return error_response(error.status_code, error.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        return error_response(422)

    @app.exception_handler(WebSocketRequestValidationError)
    async def websocket_validation_error(socket, error):
        await socket.close(code=1008)

    app.add_middleware(RequestControls)
    app.add_middleware(CORSMiddleware, **cors_options(settings))
    app.add_middleware(RequestTelemetry)
    app.include_router(router)
    app.state.api_routes = tuple(router.routes)
    if settings.static_dir.is_dir():
        app.mount("/", SPAFiles(directory=settings.static_dir, html=True), name="frontend")
    return app


app = create_app()
