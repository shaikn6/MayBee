# maybee

Local-first prototype of a conversational co-pilot (**maybe**) and a graph- and embedding-based matchmaker (**maybee**).

- **Chromatic encoder:** every message gets an OKLCH color. Hue is the pragmatic intent (curiosity 210, empathy 145, vulnerability 320, deflection 45, dominance 15, mirroring 280), chroma is urgency, lightness is authenticity against the sender's own baseline. Trigger words carry their own colors.
- **Graphify:** NetworkX conversation graph (edges weighted by Language Style Matching) and a user interaction graph, served as Cytoscape.js JSON.
- **Agents:** two LangGraph workflows (`maybe` co-pilot, `maybee` matcher) behind FastAPI. Qdrant runs in memory.

## Run

```bash
./start.sh
```

Starts the backend in dev mode with authentication disabled and opens the UI at http://127.0.0.1:5173 (API on :8000). The first run creates the Python venv and installs npm packages. The encoder uses the classifier when its local head and embedding model are available and logs a warning when it falls back to mock. Set `MAYBEE_ENCODER=mock` to select mock explicitly. With the optional MLX requirements, set `MAYBEE_SUBTEXT=mlx` and point `MAYBEE_MLX_MODEL` to a local model directory to generate subtext and suggested replies.

## Run with API keys

Production is the default when launching the backend directly. Configure at least one unique key of 24 or more characters. Use separate random keys for regular users and admins. With existing dependencies installed, build the UI and start the backend from the repository root.

```bash
(cd frontend && npm run build)
USER_KEY="$(openssl rand -hex 32)"
ADMIN_KEY="$(openssl rand -hex 32)"
export MAYBEE_API_KEYS="${USER_KEY}:u_ada,${ADMIN_KEY}:u_ben:admin"
export MAYBEE_ENV=prod
backend/.venv/bin/python -m uvicorn app.main:app --app-dir backend \
  --no-access-log --no-proxy-headers --ws-max-size "${MAYBEE_MAX_BODY_BYTES:-16384}"
```

Open http://127.0.0.1:8000 and enter the user key. The UI keeps it in session storage for the current tab. For API access from another shell, set `USER_KEY` to the configured user key and run:

```bash
curl -H "X-API-Key: ${USER_KEY}" http://127.0.0.1:8000/api/me
curl -H "X-API-Key: ${USER_KEY}" http://127.0.0.1:8000/api/matches/u_ada
```

For a remote deployment, terminate TLS at the edge and keep `/metrics` off public proxy routes. In prod, every scrape requires an admin API key. Configure Prometheus to send it in the `Authorization: Bearer <admin-key>` header:

```yaml
scrape_configs:
  - job_name: maybee
    authorization:
      type: Bearer
      credentials_file: /run/secrets/maybee_admin_key
    static_configs:
      - targets: ["127.0.0.1:8000"]
```

In dev, `/metrics` is open. Keep the server's WebSocket size limit aligned with the app limit.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAYBEE_ENV` | `prod` | Key auth in prod. Local demo access in dev. |
| `MAYBEE_API_KEYS` | Empty, fatal in prod | Comma-separated `key:user_id[:admin]` entries. |
| `MAYBEE_CORS_ORIGINS` | Empty in prod, both loopback Vite origins in dev | Comma-separated browser origins. |
| `MAYBEE_RATE_ANALYZE_PER_MIN` | `30` | Analyze requests per 60 seconds per key or peer IP. |
| `MAYBEE_RATE_READ_PER_MIN` | `300` | Read requests per 60 seconds per key or peer IP. |
| `MAYBEE_MAX_BODY_BYTES` | `16384` | HTTP request body and WebSocket message ceiling. |
| `MAYBEE_DATA_DIR` | `./data` | SQLite directory relative to the process. |
| `MAYBEE_RETENTION_DAYS` | `90` | Turn retention. Use `0` to keep turns indefinitely. |
| `MAYBEE_LOG_LEVEL` | `INFO` | Log level for JSON request records. |
| `MAYBEE_STATIC_DIR` | `frontend/dist` | Override the built UI directory. |

`/healthz` is the liveness probe. `/readyz` requires the classifier, a reachable SQLite store, and completed initialization. Mock encoder deployments report 503 for readiness. See the [API contract](CONTRACT.md) and [threat model](docs/THREAT_MODEL.md).

## Local data

The backend stores users and turns in `./data/maybee.db`, relative to its working directory. Set `MAYBEE_DATA_DIR` to choose a different directory. In containers, set it to `/data` and mount a persistent volume there. The backend rebuilds its graphs, alerts, and Qdrant profiles from SQLite at startup.

`MAYBEE_RETENTION_DAYS` defaults to 90 days. The backend removes older turns at startup and every six hours. Set it to `0` to keep turns indefinitely. Seed histories follow the same retention policy.

`DELETE /api/users/{user_id}/data` erases the user's sent turns and returns the number of turns and user rows deleted. Seed personas keep their user row. Regular keys can delete their own data. Admin keys can delete data for any user.

## Test

```bash
cd backend && .venv/bin/python -m pytest -q
cd ../frontend && npx oxlint . && npm run build
```

## Seed personas

`u_ada`, `u_ben`, `u_cleo`, `u_dev`, and `u_mira`, a subtle manipulative mirror that the asymmetric-mirroring detector flags and the matcher excludes.

API shapes: see [CONTRACT.md](CONTRACT.md).

## Safety

- **Asymmetric mirroring** flags users who rapidly converge on a partner's style and track their chroma while varying their style across partners. The matcher excludes those users for every viewer.
- **Velocity quarantine** flags a burst of high-chroma replies across several partners. The matcher hides quarantined candidates from viewers with high mean vulnerability scores. The user network outlines users flagged by either safeguard.

## License

MIT
