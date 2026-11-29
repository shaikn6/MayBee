# maybee contract (backend <-> frontend)

Ports: backend `127.0.0.1:8000`, frontend dev `5173` (Vite proxies `/api` and `/ws` to 8000).
No network at run time: LLM defaults to a deterministic rule-based mock (`MAYBEE_LLM=mock`); `MAYBEE_LLM=mlx` is optional and must degrade to mock on any import or load error. Qdrant runs in memory (`QdrantClient(":memory:")`).

## Shared shapes (JSON)
- `OKLCHColor`: `{l: 0.35-0.85, c: 0.02-0.32, h: 0-360, css: "oklch(0.62 0.18 145)", hex: "#rrggbb"}`. `hex` is the sRGB conversion (Cytoscape cannot read oklch).
- Hue map (deg): curiosity 210, empathy 145, vulnerability 320, deflection 45, dominance 15, mirroring 280.
- `TokenAttribution`: `{token, start, end, intent, weight(0-1), color: OKLCHColor}`; start/end are character offsets into `text`.
- `UtteranceTelemetry`: `{turn_id, session_id, sender_id, text, timestamp(ISO), intent_label, intent_scores{intent:float}, color: OKLCHColor, chroma_urgency, authenticity(0-1), tokens: TokenAttribution[], embedding_id}`.
  - hue = dominant intent; chroma = urgency/affect; lightness = authenticity (higher = more authentic, lower = rehearsed/divergent from sender baseline).
- `GraphEdgeMetrics`: `{latency_s, semantic_shift(0-1), lsm(0-1), weight}`.
- `Subtext`: `{breakdown: string (plain language), suggested_replies: string[3], mirroring_warning: string|null}`.
- Cytoscape elements: `{nodes: [{data: {id, label, color(hex), css, ...}}], edges: [{data: {id, source, target, lsm, width, ...}}]}`.

## Endpoints
- `POST /api/chat/analyze` body `{session_id, sender_id, text, timestamp?}` -> `{telemetry: UtteranceTelemetry, subtext: Subtext, graph: CytoElements}`. Runs the `maybe` LangGraph: ingest_message -> chromatic_encode -> update_conversation_graph -> analyze_subtext.
- `GET /api/graph/{session_id}?view=conversation|network` -> `{view, elements: CytoElements, alerts: Alert[], symmetry?: number}`. Conversation graphs have turn nodes, directed edges with LSM width, and a top-level `symmetry` score from 0 to 1. The score aligns each of two senders' turns by order and counts unmatched turns against the score. Sessions with fewer or more than two senders score 0. Network graphs (use session ID `global`) have user nodes and reciprocity/depth/convergence edges. Users flagged by either detector have `data.flagged=true`.
- `GET /api/matches/{user_id}` -> `{user_id, matches: [{user_id, name, score, reasons[]}], excluded: [{user_id, name, reason}], alerts: Alert[]}`. The `maybee` LangGraph blends the existing Qdrant psychographic and NetworkX compatibility score with 10% structural similarity. The structural embedding uses four local spectral moments of the interaction-depth-weighted adjacency, and each match includes a structural similarity reason.
  - `Flagged for asymmetric mirroring` applies to every viewer and takes precedence if both safeguards apply.
  - `Velocity quarantine (protecting high-vulnerability profile)` applies when the viewer's mean vulnerability intent score across their history is at least 0.25.
- `GET /api/users` -> `[{user_id, name, bio, color: OKLCHColor, flagged}]`.
- `GET /api/health` -> `{status:"ok", llm:"mock|mlx"}`.
- `WS /ws/chat/{session_id}`: client sends the same JSON as the POST body, server replies with the same JSON as the POST response.
- `Alert`: `{type:"asymmetric_mirroring" | "velocity_quarantine", user_id, target_id, severity(0-1), detail}`. The velocity target is the recent partner with the deepest interaction edge.

## Seed (on startup, in memory)
5 personas: `u_ada` (curious, warm), `u_ben` (analytical, deflective), `u_cleo` (vulnerable, empathic), `u_dev` (dominant, direct), `u_mira` (manipulative mirror: copies each partner's style and chroma fast, with high cross-partner variance). Each has a short synthetic chat history with at least two partners so the detector has data. `u_mira` must be flagged and excluded from every other user's matches; the others must not be flagged.

## Detector
Asymmetric mirroring for user A toward B flags when A's per-turn style distance to B's previous turn shrinks fast (convergence slope), A's chroma tracks B's chroma (high correlation), and A's style vector variance across partners is high (A behaves differently with each partner). Thresholds are module constants, documented, and covered by tests.

Velocity quarantine uses network degree, at least four distinct reply partners, and mean OKLCH chroma of at least 0.20 over up to eight turns in the five minutes ending at the user's newest turn.

## Tests (pytest, `backend/tests/`)
OKLCH mapping (hue per intent, ranges clamped, css/hex valid), LSM calculation (identical style -> ~1, disjoint -> low, symmetric, bounded), mirroring detector (flags `u_mira`, does not flag the other four, no flag on short history).

## Start
`./start.sh` at repo root: creates the venv and installs if missing, runs the backend and the Vite dev server, prints the URL. README documents it.
