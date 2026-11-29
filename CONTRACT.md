# maybee contract (backend <-> frontend)

Ports: backend `127.0.0.1:8000`, frontend dev `5173` (Vite proxies `/api` and `/ws` to 8000).
No network at run time. `MAYBEE_ENCODER=auto` (default) uses the local classifier and logs a warning when it falls back to mock. `MAYBEE_ENCODER=classifier` requires the local head and embedding model. `MAYBEE_ENCODER=mock` selects the deterministic lexicon. Qdrant runs in memory (`QdrantClient(":memory:")`).

SQLite stores users, chat sessions, participants, and turns in `$MAYBEE_DATA_DIR/maybee.db`. The data directory defaults to `./data` relative to the backend process and is created on first startup. In containers, set `MAYBEE_DATA_DIR=/data` and mount persistent storage there. Startup rebuilds the graphs, alerts, and profiles from stored turns. `MAYBEE_RETENTION_DAYS` defaults to `90`. At startup and every six hours, retention purges turns with message timestamps older than the cutoff, sessions created before the cutoff that have no turns, and sessions with no participants along with their turns. Set it to `0` to disable scheduled retention.

The subtext writer defaults to the offline template. On macOS, set `MAYBEE_SUBTEXT=mlx` and `MAYBEE_MLX_MODEL` to an existing local model directory to generate subtext and suggested replies. The API uses the template while MLX warms in the background. Failed requests after warm-up are logged and counted as fallbacks and use the template writer.

## Authentication and errors

Production is the default. Send `X-API-Key` or `Authorization: Bearer <key>` on protected HTTP requests and the WebSocket handshake. Each key identifies one user and may have the admin role. The server uses that identity for writes, including admin writes. A non-admin supplying a different sender ID receives 403. Production uses server timestamps. Session membership is stored in SQLite. Members and admins can post turns and read the conversation graph, including before the first turn. An unknown session returns 404.

In `MAYBEE_ENV=dev` every request has the dev admin identity and chat accepts supplied sender IDs and timestamps for the demo. The demo can use the open `default` session without creating it first. Production disables OpenAPI and interactive docs. The built frontend is served at `/` with browser-route fallback. API paths use API routing.

Errors use `{"error":"<code>"}`. Missing or invalid credentials return 401 (`unauthorized`, with `WWW-Authenticate: Bearer`). Access denied returns 403 (`forbidden`). Oversize requests return 413 (`body_too_large`). IDs must be 1–64 ASCII letters, digits, underscores, hyphens, or periods. Invalid input returns 422 (`invalid_input`). HTTP 429 (`rate_limited`) includes `Retry-After` in seconds. Unexpected failures return 500 with `{"error":"internal_error","request_id":"…"}`. Responses include `X-Request-ID`. Supply a UUID in that header to correlate requests, or use the generated UUID.

Read and analyze budgets use separate 60-second sliding windows per key. Requests without a valid key and dev requests share budgets per peer IP. WebSocket connects use the read budget and messages share the HTTP analyze budget.

## Environment variables

| Environment variable | Default and purpose |
| --- | --- |
| `MAYBEE_ENV` | `prod`. Set `dev` for local demo access. |
| `MAYBEE_API_KEYS` | Required in prod. Comma-separated `key:user_id[:admin]` entries. Keys must be unique and at least 24 characters. |
| `MAYBEE_CORS_ORIGINS` | Comma-separated explicit origins. Empty in prod, `http://127.0.0.1:5173,http://localhost:5173` in dev. |
| `MAYBEE_RATE_ANALYZE_PER_MIN` | `30`, per analyze budget. |
| `MAYBEE_RATE_READ_PER_MIN` | `300`, per read budget. |
| `MAYBEE_MAX_BODY_BYTES` | `16384`, HTTP and WebSocket payload limit. |
| `MAYBEE_DATA_DIR` | `./data` relative to the process. |
| `MAYBEE_RETENTION_DAYS` | `90`. Use `0` for indefinite retention. |
| `MAYBEE_LOG_LEVEL` | `INFO`, level for structured request records. |
| `MAYBEE_STATIC_DIR` | Repository `frontend/dist`, served when the directory exists. |
| `MAYBEE_ENCODER` | `auto`. Try classifier with mock fallback, require it using `classifier`, or select the lexicon mock using `mock`. |
| `MAYBEE_SUBTEXT` | Unset, selects templates. Set to `mlx` for the optional native macOS writer. |
| `MAYBEE_MLX_MODEL` | Unset. Local MLX model directory. |
| `FASTEMBED_CACHE_PATH` | Repo `.models/fastembed`. Image uses `/opt/fastembed`. Embedding cache used by inference and prefetch. Serving requests local files only. |

## Shared shapes (JSON)
- `OKLCHColor`: `{l: 0.35-0.85, c: 0.02-0.32, h: 0-360, css: "oklch(0.62 0.18 145)", hex: "#rrggbb"}`. `hex` is the sRGB conversion (Cytoscape cannot read oklch).
- With the classifier, mirroring comes from language style matching against the latest turn by another sender in the same session. It receives up to half the intent score mass. The five text intents split the remainder in proportion to their probabilities.
- Hue map (deg): curiosity 210, empathy 145, vulnerability 320, deflection 45, dominance 15, mirroring 280.
- `TokenAttribution`: `{token, start, end, intent, weight(0-1), color: OKLCHColor}`; start/end are character offsets into `text`.
- `UtteranceTelemetry`: `{turn_id, session_id, sender_id, text, timestamp(ISO), intent_label, abstained: bool (default false), intent_scores{intent:float}, color: OKLCHColor, chroma_urgency, authenticity(0-1), tokens: TokenAttribution[], embedding_id}`.
  - When abstained, display the intent as neutral. The underlying intent and scores remain available for color and inspection.
  - hue = dominant intent; chroma = urgency/affect; lightness = authenticity (higher = more authentic, lower = rehearsed/divergent from sender baseline).
- `GraphEdgeMetrics`: `{latency_s, semantic_shift(0-1), lsm(0-1), weight}`.
- `Subtext`: `{breakdown: string (plain language), suggested_replies: string[3], mirroring_warning: string|null, writer: "template|mlx"}`.
- Cytoscape elements: `{nodes: [{data: {id, label, color(hex), css, ...}}], edges: [{data: {id, source, target, lsm, width, ...}}]}`.

## Endpoints
- `POST /api/sessions` body `{with_user}` creates a session for the caller and the named user and returns HTTP 201 with `{session_id}`. The server generates a 16-character URL-safe ID from 12 random bytes. An unknown user returns 404 and selecting oneself returns 422.
- `GET /api/sessions` -> `[{session_id, created_by, created_at, participants: string[]}]`. Lists sessions the caller belongs to, newest first. `created_at` is an ISO timestamp. Legacy sessions are backfilled from stored turns. Dev sessions opened implicitly can have `created_by: null`.
- `POST /api/chat/analyze` body `{session_id, sender_id, text, timestamp?}` -> `{telemetry: UtteranceTelemetry, subtext: Subtext, graph: CytoElements}`. Runs the `maybe` LangGraph: ingest_message -> chromatic_encode -> update_conversation_graph -> analyze_subtext.
- `GET /api/graph/{session_id}?view=conversation|network` -> `{view, elements: CytoElements, alerts: Alert[], symmetry?: number}`. Non-admins must participate in the session to read its graph. The global network view is available to authenticated users and has no message text. Non-admins see only their own node and nodes in their match list, with edges between those nodes. Their network response omits per-node flag fields and returns an empty alerts array. Conversation responses include only alerts involving the caller for non-admins. Conversation graphs have turn nodes, directed edges with LSM width, and a top-level `symmetry` score from 0 to 1. The score aligns each of two senders' turns by order and counts unmatched turns against the score. Sessions with fewer or more than two senders score 0. Network graphs (use session ID `global`) have user nodes and reciprocity/depth/convergence edges. In the full admin network, users flagged by either detector have `data.flagged=true`.
- `GET /api/matches/{user_id}` is scoped to the caller unless admin. Returns `{user_id, matches: [{user_id, name, score, reasons[]}], excluded: [{user_id, name, reason}], alerts: Alert[]}`. The `maybee` LangGraph blends the existing Qdrant psychographic and NetworkX compatibility score with 10% structural similarity. The structural embedding uses four local spectral moments of the interaction-depth-weighted adjacency, and each match includes a structural similarity reason.
  - `Flagged for asymmetric mirroring` applies to every viewer and takes precedence if both safeguards apply.
  - `Velocity quarantine (protecting high-vulnerability profile)` applies when the viewer's mean vulnerability intent score across their history is at least 0.25.
- `GET /api/me` -> `{user_id, admin, dev}`.
- `GET /api/users` -> `[{user_id, name, bio?, color: OKLCHColor, flagged}]`. Non-admins receive their own bio and minimal candidate profiles containing only `user_id`, `name`, `color`, and `flagged`. Admins receive every profile with its bio.
- Public `GET /api/health` returns `{status:"ok"}`. Admins also receive `{status:"ok", llm:"mock", encoder:"classifier|mock", subtext:"template|mlx", subtext_fallbacks:int, subtext_ready:bool, store:"ok", turns:int}`. `turns` is the number of stored turns. Template mode is ready immediately. MLX is ready after a successful warm-up.
- `DELETE /api/users/{user_id}/data` -> `{turns_deleted: int, user_deleted: int, sessions_deleted: int, memberships_removed: int}`. Removes the user’s turns and memberships, clears their creator references, and removes sessions with no remaining participants along with any turns in those sessions. `turns_deleted` includes turns removed with those sessions. `user_deleted` is 1 when the user row is removed and 0 otherwise. Seed user rows are kept. Repeating the request returns zero counts. A non-admin may delete their own data. Admins may delete data for any user.
- Public `GET /healthz` returns 200 for liveness. Public `GET /readyz` returns 200 after seed/rebuild with the classifier loaded and a reachable store, and 503 otherwise.
- `GET /metrics` exposes Prometheus request count and latency by route and status, analyses, subtext fallbacks, alert counts by type, rate-limit rejections, and stored turns. Every request in prod requires an admin API key. Prometheus must send `Authorization: Bearer <admin-key>`. The endpoint is open in dev.
- `WS /ws/chat/{session_id}`: failed handshake checks close with code 1008 before acceptance. Send a text frame with the POST JSON and an ID matching the path. The server replies with the POST response shape or an error object. Rate-limit errors include `retry_after` in seconds.
- The subtext mirroring advisory applies only when an asymmetric mirroring alert targets the current sender and its flagged sender appears in the current session.
- `Alert`: `{type:"asymmetric_mirroring" | "velocity_quarantine", user_id, target_id, severity(0-1), detail, evidence?: string|null}`. Evidence summarizes the reply and distinct partner counts. The velocity target is the recent partner with the deepest interaction edge.

## Seed (first startup)
5 personas: `u_ada` (curious, warm), `u_ben` (analytical, deflective), `u_cleo` (vulnerable, empathic), `u_dev` (dominant, direct), `u_mira` (manipulative mirror: copies each partner's style and chroma fast, with high cross-partner variance). Each has a short synthetic chat history with at least two partners so the detector has data. The histories are written once and are subject to retention and deletion. With the full seed history, the detector flags only `u_mira`, and the matcher excludes her from every other user's matches.

## Detector
The graph stores each turn's sender, reply partner (if any), timestamp, function-word category rates, and OKLCH chroma. Alert severity is the detector score from 0 to 1. An alert requires both the score threshold and minimum evidence.

- Asymmetric mirroring scores a directed pair using the weakest of three signals: falling style distance to the partner's previous turns, chroma correlation, and variation in the sender's style across partners. The sender's style must also move more than the partner's. The minimum evidence is four replies to that partner and two distinct partners overall.
- Velocity quarantine scores mean chroma divided by maximum chroma over up to eight turns in the five minutes ending at the sender's newest turn. It requires replies to at least four distinct partners in that window.

Named thresholds in `backend/app/services/graphify.py` were selected on calibration seeds. [The detector report](backend/ml/reports/detectors.md) documents held-out synthetic results, including the false-positive rate for organic convergence.

## Tests (pytest, `backend/tests/`)
OKLCH mapping (hue per intent, ranges clamped, css/hex valid), LSM calculation (identical style -> ~1, disjoint -> low, symmetric, bounded), mirroring detector (flags `u_mira`, does not flag the other four, no flag on short history).

## Start
`./start.sh` at repo root: creates the venv and installs if missing, runs the backend and the Vite dev server, prints the URL. README documents it.
