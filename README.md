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

## Docker quick start

Copy `.env.example` to `.env`. Generate a key with the command below and replace the placeholder in `MAYBEE_API_KEYS` with the output, keeping the `:u_ada` suffix. For multiple users, use comma-separated `key:user_id[:admin]` entries and generate each key separately.

```bash
cp .env.example .env
python -c "import secrets;print(secrets.token_urlsafe(32))"
# Edit .env, then start the service.
docker compose up --build -d
```

Open http://127.0.0.1:8000 and enter the key. Compose stores SQLite in the `maybee-data` volume. The image build downloads dependencies and the embedding models. The container uses the bundled models at runtime. GitHub Actions builds the image and checks readiness and API authentication with container networking disabled.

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

## CI gates and local checks

The workflow runs on pull requests and pushes to `main`. Use `ci-ok` as the single required status check. It passes only when the backend, model gate, frontend, and Docker jobs succeed. The backend runs `pip-audit -r backend/requirements.txt` and the frontend runs `npm audit --omit=dev --audit-level=high`. Audit findings are logged and audit failures fail their respective jobs.

Install `backend/requirements-dev.txt` for backend checks or `backend/requirements-ml.txt` for model evaluations. Install the frontend dependencies before running the frontend checks.

### Backend

If the embedding models are missing from your cache, first run `.venv/bin/python ml/prefetch_embeddings.py` from `backend/`.

```bash
cd backend
.venv/bin/ruff check .
.venv/bin/mypy app
.venv/bin/python -m pytest tests -q --cov=app --cov-report=term-missing --cov-fail-under=92
```

The backend suite measured 95% line coverage. CI requires 92%. Run `.venv/bin/ruff format --check` for a formatting audit. The existing formatting differences are outside the CI gate.

### Model evaluations

From `backend/`, check the committed reports with `.venv/bin/python ml/gate.py`. To regenerate the reports as CI does, run the following. A fresh cache needs network access for the GoEmotions dataset and embedding models.

```bash
.venv/bin/python ml/prefetch_embeddings.py
.venv/bin/python ml/sample_data.py ml/data
.venv/bin/python ml/evaluate.py classifier
.venv/bin/python ml/evaluate.py majority
.venv/bin/python ml/evaluate.py mock
.venv/bin/python ml/sim/run_detector_eval.py
.venv/bin/python ml/gate.py
```

The classifier must reach 0.44 macro-F1 against Claude and beat each baseline by at least 0.25. On held-out simulation seeds, mirroring needs at least 0.85 recall and 0.80 precision, and velocity needs at least 0.90 recall. Each negative scenario family must stay at or below 0.10 false-positive rate. The gate checks that all four reports match the current classifier head, record the 400-example evaluation corpus, and were generated at or after the head file’s modification time. Regenerate the reports after a fresh checkout before running the gate if checkout refreshed the head file’s timestamp. CI uploads the evaluation reports for seven days.

### Frontend

```bash
cd frontend
npm test
npm run lint
npm run build
```

### Container smoke test

CI generates a temporary API key, validates the Compose configuration with `docker compose config -q`, builds the image, and starts a container with networking disabled and a read-only root filesystem. The smoke test waits for readiness, checks that the users API requires a key, and uses a generated admin key to create a session and analyze a message. It checks that the response includes an intent label and six intent scores.

### Known gaps

- Base images use tags and requirements use version pins. Digest and hash pins are still pending.
- Image publishing and image vulnerability scanning are still pending.
- API keys are passed as plain environment variables.
- CI builds the Docker image. The image has yet to be built on a developer machine.

## Seed personas

`u_ada`, `u_ben`, `u_cleo`, `u_dev`, and `u_mira`, a subtle manipulative mirror that the asymmetric-mirroring detector flags and the matcher excludes.

API shapes: see [CONTRACT.md](CONTRACT.md).

## Safety

- **Asymmetric mirroring** flags users who rapidly converge on a partner's style and track their chroma while varying their style across partners. The matcher excludes those users for every viewer.
- **Velocity quarantine** flags a burst of high-chroma replies across several partners. The matcher hides quarantined candidates from viewers with high mean vulnerability scores. The user network outlines users flagged by either safeguard.

## License

MIT
