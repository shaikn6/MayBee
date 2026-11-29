# maybee

Local-first prototype of a conversational co-pilot (**maybe**) and a graph- and embedding-based matchmaker (**maybee**).

| Area | Status and evidence |
| --- | --- |
| Intent classification | On 400 held-out public Reddit comments, the classifier scores **0.4656** macro-F1 and **0.5175** accuracy against the primary labels. The held-out labels were LLM-produced, with Claude as primary and GPT as second annotator (Cohen’s kappa **0.59**). The always-`other` baseline scores **0.1227** macro-F1 and **0.5825** accuracy. The word-list mock scores **0.0408** macro-F1 and **0.0625** accuracy. [Classifier report](backend/ml/reports/classifier.json), [majority baseline](backend/ml/reports/majority.json), [mock baseline](backend/ml/reports/mock.json) |
| Detectors | Held-out synthetic mirroring recall **92.71%**, precision **84.76%**, and **8.3%** false positives on organic convergence (8 of 96). Velocity recall **100%** and precision **96.97%**. [Detector report](backend/ml/reports/detectors.md) |
| CI gates | `ci-ok` requires backend lint, types, tests with at least 92% coverage, dependency audit, model and detector quality floors, frontend lint/test/build/audit, and a Docker build with an offline container smoke test. [CI workflow](.github/workflows/ci.yml) |
| Unmeasured or unverified | [Known limits in the model card](docs/MODEL_CARD.md#known-limits-read-before-trusting-a-colour) |

[Architecture](docs/ARCHITECTURE.md) · [Operator runbook](docs/RUNBOOK.md) · [Model card](docs/MODEL_CARD.md) · [Threat model](docs/THREAT_MODEL.md) · [API contract](CONTRACT.md) · [Decisions](docs/DECISIONS.md)

## Run

```bash
./start.sh
```

Starts the backend in dev mode with authentication disabled and serves the UI at http://127.0.0.1:5173 (API on :8000). The first run creates the Python venv and installs npm packages. The encoder uses the classifier when its local head and both embedding models are available and logs a warning when it falls back to mock. Set `MAYBEE_ENCODER=mock` to select mock explicitly. With the optional MLX requirements, set `MAYBEE_SUBTEXT=mlx` and point `MAYBEE_MLX_MODEL` to a local model directory to generate subtext and suggested replies.

## Docker quick start

Copy `.env.example` to `.env`. Generate a key with the command below and replace the placeholder in `MAYBEE_API_KEYS` with the output, keeping the `:u_ada` suffix. For multiple users, use comma-separated `key:user_id[:admin]` entries and generate each key separately.

```bash
cp .env.example .env
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'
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

See the [environment-variable table](CONTRACT.md#environment-variables) and [runbook](docs/RUNBOOK.md) for health checks, backup, retention, and data erasure. The backend stores SQLite in `./data/maybee.db` by default and rebuilds its graphs, alerts, and Qdrant profiles at startup. Follow the [deployment rule](docs/ARCHITECTURE.md#deployment-and-configuration).

## CI gates and local checks

The workflow runs on pull requests and pushes to `main`. `ci-ok` is the intended single required status check; branch protection is not configured yet, so nothing enforces it today. It passes only when the backend, model gate, frontend, and Docker jobs succeed. The backend runs `pip-audit -r backend/requirements.txt` and the frontend runs `npm audit --omit=dev --audit-level=high`. Audit findings are logged and audit failures fail their respective jobs.

Install `backend/requirements-dev.txt` for backend checks or `backend/requirements-ml.txt` for model evaluations. Install the frontend dependencies before running the frontend checks.

### Backend

If the embedding models are missing from your cache, first run `.venv/bin/python ml/prefetch_embeddings.py` from `backend/`.

```bash
cd backend
.venv/bin/ruff check .
.venv/bin/mypy app
.venv/bin/python -m pytest tests -q --cov=app --cov-report=term-missing --cov-fail-under=92
```

CI requires 92% line coverage.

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

## Seed personas

`u_ada`, `u_ben`, `u_cleo`, `u_dev`, and `u_mira`, a subtle manipulative mirror that the asymmetric-mirroring detector flags and the matcher excludes.

API shapes: see [CONTRACT.md](CONTRACT.md).

## Safety

- **Asymmetric mirroring** flags users who rapidly converge on a partner's style and track their chroma while varying their style across partners. The matcher excludes those users for every viewer.
- **Velocity quarantine** flags a burst of high-chroma replies across several partners. The matcher hides quarantined candidates from viewers with high mean vulnerability scores. The user network outlines users flagged by either safeguard.

## License

MIT
