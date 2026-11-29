import hmac
import json
import logging
from collections import deque
from math import ceil
from time import monotonic, perf_counter
from uuid import UUID, uuid4

from fastapi import HTTPException
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.routing import Match

from app.settings import Principal, digest

logger = logging.getLogger("maybee.requests")


class Metrics:
    def __init__(self):
        registry = self.registry = CollectorRegistry()
        labels = ("route", "status")
        self.requests = Counter("maybee_requests_total", "HTTP requests", labels, registry=registry)
        self.latency = Histogram("maybee_request_duration_seconds", "HTTP latency", labels, registry=registry)
        self.analyze = Counter("maybee_analyze_total", "Successful analyses", registry=registry)
        self.fallbacks = Gauge("maybee_subtext_fallbacks", "Subtext fallbacks since startup", registry=registry)
        self.alerts = Gauge("maybee_alerts", "Current alerts", ("type",), registry=registry)
        self.rejected = Counter("maybee_rate_limited_total", "Rate limit rejections", ("budget",), registry=registry)
        self.turns = Gauge("maybee_store_turns", "Stored turns", registry=registry)


class RateLimiter:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.windows = {}
        self.sweep_at = 0

    def check(self, identity, budget, limit):
        now = self.clock()
        if now >= self.sweep_at:
            self.windows = {key: window for key, window in self.windows.items() if window[-1] > now - 60}
            self.sweep_at = now + 60
        key = (identity, budget)
        if key not in self.windows and len(self.windows) >= 10000:
            return max(1, ceil(self.sweep_at - now))
        window = self.windows.setdefault(key, deque())
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= limit:
            return max(1, ceil(window[0] + 60 - now))
        window.append(now)
        return None


def authenticate(connection):
    settings = connection.app.state.settings
    if settings.env == "dev":
        connection.state.principal = Principal("dev", admin=True)
        return
    key = connection.headers.get("x-api-key")
    if key is None:
        scheme, _, token = connection.headers.get("authorization", "").partition(" ")
        key = token if scheme.lower() == "bearer" else ""
    candidate = digest(key)
    for key_digest, principal in settings.keys:
        if hmac.compare_digest(candidate, key_digest):
            connection.state.principal = principal
            connection.state.key_digest = key_digest


def require_user(connection):
    principal = getattr(connection.state, "principal", None)
    if principal is None:
        raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})
    return principal


def rate_limit(connection, budget):
    state = connection.app.state
    identity = getattr(connection.state, "key_digest", None)
    if identity is None:
        identity = connection.client.host if connection.client else ""
    retry = state.limiter.check(identity, budget, getattr(state.settings, f"{budget}_rate"))
    if retry is not None:
        state.metrics.rejected.labels(budget).inc()
        raise HTTPException(429, "rate_limited", headers={"Retry-After": str(retry)})


ERRORS = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found",
          405: "method_not_allowed", 413: "body_too_large", 422: "invalid_input", 429: "rate_limited"}


def error_response(status, headers=None):
    return JSONResponse({"error": ERRORS.get(status, "request_failed")}, status, headers=headers)


def is_api(path):
    return path == "/api" or path.startswith("/api/")


def route_template(scope):
    route = scope.get("route")
    if route is not None:
        return route.path
    for route in scope["app"].state.api_routes:
        if route.matches(scope)[0] == Match.FULL:
            return route.path
    return None


def cors_options(settings):
    return dict(allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "DELETE"],
                allow_headers=["*"], expose_headers=["Retry-After", "X-Request-ID", "WWW-Authenticate"])


class RequestControls:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = HTTPConnection(scope)
        try:
            if is_api(request.url.path) or request.url.path == "/metrics":
                authenticate(request)
                budget = "analyze" if request.url.path.rstrip("/") == "/api/chat/analyze" and scope["method"] == "POST" else "read"
                rate_limit(request, budget)
                if is_api(request.url.path) and request.url.path != "/api/health" and route_template(scope):
                    require_user(request)
            if scope["method"] not in {"GET", "HEAD", "OPTIONS"}:
                limit = request.app.state.settings.max_body_bytes
                length = request.headers.get("content-length")
                if length is not None and (not length.isascii() or not length.isdecimal()):
                    raise HTTPException(400)
                if length is not None and len(length.lstrip("0")) > len(str(limit)):
                    raise HTTPException(413)
                if length is not None and int(length.lstrip("0") or "0") > limit:
                    raise HTTPException(413)
                body = bytearray()
                while True:
                    frame = await receive()
                    if frame["type"] == "http.disconnect":
                        return
                    chunk = frame.get("body", b"")
                    if len(body) + len(chunk) > limit:
                        raise HTTPException(413)
                    body.extend(chunk)
                    if not frame.get("more_body"):
                        break
                original_receive = receive

                async def receive():
                    nonlocal body
                    if body is None:
                        return await original_receive()
                    frame = {"type": "http.request", "body": bytes(body)}
                    body = None
                    return frame
        except HTTPException as error:
            return await error_response(error.status_code, error.headers)(scope, receive, send)
        await self.app(scope, receive, send)


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                               "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
}


class RequestTelemetry:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = perf_counter()
        request = HTTPConnection(scope)
        try:
            request_id = str(UUID(Headers(scope=scope).get("x-request-id", "")))
        except ValueError:
            request_id = str(uuid4())
        status = 500
        response_started = False

        async def send_response(message):
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers.update(SECURITY_HEADERS)
                headers["X-Request-ID"] = request_id
                if is_api(request.url.path) or request.url.path == "/metrics":
                    headers["Cache-Control"] = "no-store"
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        except Exception:
            if not response_started:
                response = JSONResponse({"error": "internal_error", "request_id": request_id}, 500)
                await CORSMiddleware(response, **cors_options(request.app.state.settings))(scope, receive, send_response)
        finally:
            latency = perf_counter() - started
            route = route_template(scope) or "unmatched"
            metrics = request.app.state.metrics
            metrics.requests.labels(route, status).inc()
            metrics.latency.labels(route, status).observe(latency)
            principal = getattr(request.state, "principal", None)
            user_hash = digest(principal.user_id).hex() if principal else "anon"
            method = scope["method"]
            if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}:
                method = "OTHER"
            record = dict(request_id=request_id, method=method, route=route, status=status,
                          latency_ms=round(latency * 1000, 3), user_id=user_hash)
            logger.log(logging.getLevelName(request.app.state.settings.log_level), "%s", json.dumps(record))
