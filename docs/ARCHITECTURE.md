# Architecture

maybee is a local-first prototype for reading conversational signals and exploring candidate matches. The browser shows color-coded intent, attributed words, suggested replies, conversation topology, and match results. These are advisory. Decisions about a person's motives, eligibility, or safety are outside the intended use. See the [model card](MODEL_CARD.md), [API contract](../CONTRACT.md), and [threat model](THREAT_MODEL.md).

## Components

```mermaid
flowchart TD
    UI[Browser UI] --> Telemetry[Request telemetry and security headers]
    Telemetry --> CORS[CORS]
    CORS --> Controls[Request controls]
    Controls --> API[FastAPI app]
    UI -->|WebSocket| API
    Controls --> Auth[Authentication and policy]
    API --> Auth
    API --> Maybe[LangGraph maybe]
    API --> Maybee[LangGraph maybee]
    Maybe --> Encoder[Intent classifier and color encoder]
    Encoder --> ONNX[Two ONNX embedding models and logistic head]
    Encoder --> Occlusion[Word occlusion attribution]
    Maybe --> Graph[NetworkX graph repository]
    Maybe --> Vector[In memory Qdrant vector repository]
    Maybe --> Store[SQLite source of truth]
    Maybe --> Writer[Subtext writer]
    Writer --> Template[Default templates]
    Writer --> MLX[Optional MLX with guards and fallback counter]
    MLX --> Template
    Maybee --> Graph
    Maybee --> Vector
    Store --> Replay[Derived state rebuild and catch up]
    Replay --> Graph
    Replay --> Vector
```

The React UI can run in Vite in development. FastAPI serves the built UI when the static directory exists. The HTTP middleware runs outermost to innermost as request telemetry, CORS, and request controls. Telemetry supplies request IDs, security headers, API and metrics cache controls, JSON request logs, and Prometheus HTTP metrics. Controls authenticate and apply per-key or per-peer-IP sliding windows on API and metrics requests, and bound HTTP bodies before parsing. WebSocket handlers enforce their own handshake, message budget, and payload checks.

Production maps key digests to users and roles. Clients send `X-API-Key` or a bearer header, with the former taking precedence. Routes enforce ownership or admin privileges and, where required, membership in a known session. Network, user, and invite visibility share the matcher’s exclusion policy for regular users. Admins can see all candidates. Development assigns an admin principal without checking credentials.

The encoder concatenates CPU ONNX embeddings from `BAAI/bge-base-en-v1.5` and `BAAI/bge-small-en-v1.5`, then applies the shipped multinomial logistic head. Its abstention threshold is 0.35 for the best non-`other` probability. Batched word occlusion measures the effect of leaving individual words out, with up to 48 spans. The color encoder combines text scores with a style-based mirroring signal and emits OKLCH and hex values.

NetworkX holds the directed conversation graph, the user interaction graph, and per-turn detector features. Qdrant holds six-dimensional mean intent profiles in memory for cosine search. The `maybee` workflow ranks complementary profiles using vector similarity (63%), network compatibility (27%), and depth-weighted spectral similarity (10%), then applies candidate exclusions.

## POST /api/chat/analyze and the global lock

1. Before taking the global `RLock`, HTTP middleware authenticates, rate-limits, and reads the bounded body. FastAPI validates the message and the route requires a principal.
2. Under the lock, production checks sender ownership and session access, then sets the sender to the authenticated user and discards any client timestamp. The `maybe` workflow normalizes the timestamp, computes authenticity and style matching, and runs classification, occlusion, and color encoding.
3. Still under the lock, the workflow commits the turn to SQLite, ingests it into NetworkX, refreshes live detector state, updates the sender’s Qdrant profile, and captures the conversation graph and subtext context. The context includes up to six sender turns, the last counterpart message, up to three trigger words, and a warning if an asymmetric mirroring alert targets the sender and its flagged user appears in the session. A backdated dev turn or an ingestion failure can trigger synchronous replay while this lock is held. After recovery from an ingestion failure, the original error is re-raised even though the turn was already committed.
4. After releasing the lock, the writer converts the captured context into a subtext response. Templates are deterministic. Optional native macOS MLX uses a local model, warms asynchronously, and permits one generation at a time with an eight-second caller timeout. It rejects instruction-like input, invalid output shape, URLs, and new numeric tokens, month names, or weekdays in replies. Errors after warm-up increment the fallback counter and return templates. Templates served before warm-up completes do not increment the counter. The handler attaches the captured warning, increments the successful-analysis counter, and returns telemetry, subtext, and graph.

## Rebuild and catch-up

Startup opens and migrates SQLite, initializes the encoder, seeds five synthetic personas and their histories if there are no users, and rebuilds before marking the app initialized. Retention and erasure serialize through a separate maintenance lock. For those operations, requests can continue using the published repositories during the initial replay.

1. Open a read-only SQLite WAL snapshot and record the maximum turn rowid. Load surviving users and turns, filtering out rows that the maintenance operation will remove. Replay by timestamp and rowid through the shared ingestion path, using stored telemetry and style vectors.
2. Finalize the replayed graphs and alerts, fill Qdrant profiles, and compile replacement workflows.
3. Acquire the global lock and read surviving rows above the watermark. If the earliest tail timestamp precedes the latest replayed timestamp, discard the replacement and retry with a fresh snapshot. After three such retries, take the lock for the entire fourth pass.
4. Ingest the tail through the live path. Commit any deletion or expiry, publish the replacement graphs, vectors, workflows, and latest timestamp, close the old vector client, and clear text-related caches while holding the lock. Maintenance then requests a truncating WAL checkpoint on a separate connection after releasing the global lock.

## SQLite data model

| Table | Contents and constraints |
| --- | --- |
| `schema_version` | Applied migration numbers. Startup applies pending migrations in an immediate transaction and rejects unsupported versions. |
| `users` | User ID, name, bio, creation time, and seed flag. |
| `turns` | Turn ID, session ID, sender ID, raw text, UTC timestamp, creation time, intent scores and label, chroma, urgency, authenticity, abstention, token attribution, and style vector. Sender references `users`. Session ID has no foreign key. Timestamp, sender, and session plus timestamp are indexed. |
| `sessions` | Session ID, creation time, and nullable creator. Deleting a creator sets the reference to NULL. |
| `session_participants` | Composite key of session and user, indexed by user for lookup. Deleting either referenced row cascades to memberships. |

Migration 1 creates users and turns. Migration 2 adds sessions and backfills existing sessions from turns with no creator and sender-derived memberships. Migration 3 inserts missing users for legacy invitations and adds creator and membership foreign keys. The live connection enables foreign keys, WAL, and secure deletion.

Retention and erasure remove eligible SQLite records and rebuild derived state from the records that remain. [Runbook procedure](RUNBOOK.md#erase-user-data-and-manage-retention) · [API contract](../CONTRACT.md#endpoints) · [Threat model](THREAT_MODEL.md#threats-and-existing-mitigations)

## Detectors and calibration

- **Asymmetric mirroring** scores each directed sender-partner pair using the weakest of falling style distance to the partner’s preceding turns, positive chroma correlation, and cross-partner style variation. The sender must move more than the partner, with at least four replies to that partner and two partners overall. At a score of approximately 0.193699 or higher, the matcher excludes the flagged user for every viewer.
- **Velocity quarantine** scores mean chroma divided by maximum chroma over up to eight turns within five minutes of the sender’s newest turn. It requires at least four distinct reply partners and a score of approximately 0.520026 or higher. The matcher applies this exclusion for viewers whose mean vulnerability score is at least 0.25.
- **Conversation symmetry** aligns the two senders’ turns by ordinal position, sums their style matching scores, and divides by the longer trajectory length. Unpaired turns and distinct texts with no function-word evidence contribute zero. Sessions with other than two senders return zero. The value is descriptive and has no alert threshold.

The simulator varies style and chroma noise at three difficulties on labeled synthetic behavior families. It selects mirroring and velocity thresholds to maximize calibration recall under a 5% false-positive cap per negative family, with an F1 fallback if no threshold qualifies. Ties favor fewer false positives and then proximity to the legacy threshold. Disjoint held-out seeds measure recall, precision, and each negative family’s false-positive rate. [Detector report](../backend/ml/reports/detectors.md)

## Deployment and configuration

Run **one replica only, with one Uvicorn worker**. The rate limiter, locks, graphs, alerts, and Qdrant profiles all live in one process, and a shared SQLite volume would leave separate processes with divergent derived state. Compose binds HTTP to host loopback, mounts the named data volume at `/data`, and uses a read-only container root and writable `/tmp`. The image bundles the CPU embedding cache and runs as UID and GID 10001.

See the [environment-variable table](../CONTRACT.md#environment-variables).

## Design decisions

[Decision history](DECISIONS.md)
