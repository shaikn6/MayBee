from contextlib import asynccontextmanager
from threading import RLock, Thread
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.agents.workflow import build_workflows
from app.schemas import ChatMessage
from app.seed import seed
from app.services.chromatic_encoder import ChromaticEncoder
from app.services.graphify import GraphRepository
from app.services.subtext import MlxSubtext, build_subtext_writer
from app.services.vectors import VectorRepository

lock = RLock()


@asynccontextmanager
async def lifespan(app):
    app.state.encoder = ChromaticEncoder()
    app.state.graphs = GraphRepository()
    writer = app.state.subtext_writer = build_subtext_writer()
    vectors = VectorRepository()
    try:
        app.state.maybe, app.state.maybee = build_workflows(
            app.state.encoder, app.state.graphs, vectors,
        )
        seed(app.state.graphs, app.state.maybe)
        if isinstance(writer, MlxSubtext):
            Thread(target=writer.warm, daemon=True).start()
        yield
    finally:
        vectors.client.close()


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.post("/api/chat/analyze")
def analyze(message: ChatMessage):
    with lock:
        graphs = app.state.graphs
        graphs.ensure_user(message.sender_id)
        state = app.state.maybe.invoke({"message": message})
        writer = app.state.subtext_writer
    telemetry = state["telemetry"]
    subtext = writer.write(telemetry, state["context"])
    subtext.mirroring_warning = state["mirroring_warning"]
    return {"telemetry": telemetry, "subtext": subtext, "graph": state["graph"]}


@app.get("/api/graph/{session_id}")
def graph(session_id: str, view: Literal["conversation", "network"] = "conversation"):
    with lock:
        graphs = app.state.graphs
        result = dict(view=view, elements=graphs.cytoscape(session_id, view), alerts=graphs.alerts)
        if view == "conversation":
            result["symmetry"] = graphs.symmetry(session_id)
        return result


@app.get("/api/matches/{user_id}")
def matches(user_id: str):
    with lock:
        if user_id not in app.state.graphs.network:
            raise HTTPException(404, "Unknown user")
        return app.state.maybee.invoke({"user_id": user_id})["result"]


@app.get("/api/users")
def users():
    with lock:
        graphs = app.state.graphs
        return [dict(user_id=user_id, **data, flagged=graphs.flagged(user_id))
                for user_id, data in graphs.network.nodes(data=True)]


@app.get("/api/health")
def health():
    encoder = app.state.encoder.backend
    writer = app.state.subtext_writer
    return {"status": "ok", "llm": "mock", "encoder": encoder,
            "subtext": writer.backend, "subtext_fallbacks": writer.fallbacks, "subtext_ready": writer.ready}


@app.websocket("/ws/chat/{session_id}")
async def chat(socket: WebSocket, session_id: str):
    await socket.accept()
    try:
        while True:
            try:
                message = ChatMessage.model_validate_json(await socket.receive_text())
                if message.session_id != session_id:
                    await socket.send_json({"detail": "session_id must match the WebSocket path"})
                    continue
            except ValidationError as error:
                await socket.send_json({"detail": error.errors(include_context=False)})
                continue
            result = await run_in_threadpool(analyze, message)
            await socket.send_json(jsonable_encoder(result))
    except WebSocketDisconnect:
        pass
