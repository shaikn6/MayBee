# Operator runbook

## Prerequisites and first start

Follow the [deployment rule](ARCHITECTURE.md#deployment-and-configuration). Use Docker with the Compose plugin, Python 3 for key generation, and curl for probes. Building the image needs access to the base images, dependency registries, and embedding model downloads. The resulting image uses its bundled embedding cache offline. Keep the Compose data volume persistent. For a native development launch, see the [README](../README.md).

From the repository root:

```sh
umask 077
cp .env.example .env
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'
```

On first setup only, replace `CHANGE_ME` in `.env` with the generated value and retain the `:u_ada` suffix. Generate a separate key for each user and a separate admin credential for operations. Add entries as comma-separated `key:user_id[:admin]` values. Use a key of at least 24 characters. Restrict access to `.env` and avoid putting credentials in logs or source control.

```sh
docker compose config -q
docker compose up --build -d
curl -fsS http://127.0.0.1:8000/readyz
```

Retry the probe during startup until it returns HTTP 200 and `{"status":"ok"}`. Inspect the logs if failures persist. With `KEY` set to the configured regular key, run `curl -H "X-API-Key: $KEY" http://127.0.0.1:8000/api/me`. Expect HTTP 200 and `{"user_id":"u_ada","admin":false,"dev":false}` for the example user. Open the loopback UI on port 8000 and enter the regular key.

## Normal operations

```sh
docker compose ps
docker compose logs --tail=100 app
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/api/health
```

| Endpoint | Semantics |
| --- | --- |
| `/healthz` | Unauthenticated liveness. A running handler returns 200 with `status: ok`. |
| `/readyz` | Unauthenticated readiness. Requires completed initialization, the classifier backend, no synchronous recovery rebuild, an immediately available global lock, and a successful SQLite query. Otherwise returns 503. Startup can also leave the probe unreachable. An ordinary maintenance replay can serve the published state and pass readiness until locked catch-up. The Docker healthcheck uses this endpoint. |
| `/api/health` | Public shallow status. With an admin key it reports the encoder, subtext backend, readiness and fallback count, store status and stored-turn count. The legacy `llm` field is fixed at `mock`. This route consumes the read budget. |

Keep `/metrics` on a private scrape route. In production send an admin key in the `Authorization: Bearer` header. Scrapes consume the read budget and take the global lock to sample turns, alerts, and subtext fallbacks. Dev metrics are open.

| Metric | Meaning and suggested alert |
| --- | --- |
| `maybee_requests_total{route,status}` | HTTP request counter. Investigate sustained server errors or read quota exhaustion. |
| `maybee_request_duration_seconds{route,status}` | HTTP latency histogram with bucket, count, and sum series. Track latency by route. |
| `maybee_analyze_total` | Successful analyses across HTTP and WebSocket. |
| `maybee_subtext_fallbacks` | Gauge of counted MLX fallbacks since startup. Investigate sustained increases, allowing for restart resets. Check admin health separately for an MLX writer that never became ready. |
| `maybee_alerts{type}` | Current alert counts for `asymmetric_mirroring` and `velocity_quarantine`. |
| `maybee_rate_limited_total{budget}` | Rejections for the `read` and `analyze` budgets. Alert on sustained increases above normal traffic levels. |
| `maybee_store_turns` | Current number of stored turns. Alert on unexpected growth or drops outside known retention, erasure, and restore events. |

Prometheus also emits creation timestamps for instantiated counters and histogram series. Probe readiness independently and alert on sustained 503s or connection failures. Single-poll failures can be lock contention. Alert on unusually long rebuilds using the application's INFO log message `Rebuilt maybee derived state in … seconds` if application INFO logging is collected. There is no dedicated rebuild duration metric. `MAYBEE_LOG_LEVEL` controls request log records only.

For rate-limit errors, honor HTTP `Retry-After` or WebSocket `retry_after` and check the budget label. Valid keys have separate quotas, and requests without a matched key share the effective peer IP quota.

## Back up SQLite online

Run these commands from the repo root with the Compose service up and its default `/data` directory. Move any existing `./maybee-backup.db` to its archival location before running the commands again. The SQLite backup API includes committed data from the WAL in a consistent database file.

```sh
umask 077
docker compose exec -T app python - > ./maybee-backup.db <<'PY'
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

with tempfile.TemporaryDirectory(dir="/tmp") as directory:
    path = Path(directory) / "maybee-backup.db"
    with closing(sqlite3.connect("file:/data/maybee.db?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(path)) as backup:
            source.backup(backup)
            assert backup.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert backup.execute("PRAGMA foreign_key_check").fetchall() == []
            count = backup.execute("SELECT count(*) FROM turns").fetchone()[0]
    with path.open("rb") as backup_file:
        shutil.copyfileobj(backup_file, sys.stdout.buffer)
    sys.stdout.buffer.flush()
    print("Backup turns:", count, file=sys.stderr)
PY
```

For a native installation, run the Python block with the source path set to the configured data directory and redirect stdout to your backup file. Store backup files in access-controlled storage. Use the printed turn count as one restore check.

If storage fills up, check free space on the volume and host, including WAL growth. Free space outside the live SQLite files or expand storage. Then check readiness and take a fresh backup to verify integrity.

## Restore SQLite

Stop the app before changing database files. The restore command reads the backup from stdin, checks it in `/data`, and moves the existing database and sidecars to a new directory on that volume before installing the backup. Leave the old files available until the restore is confirmed. Adjust the path if your deployment overrides `/data`.

```sh
docker compose stop app
docker compose run --rm --no-deps -T --entrypoint python app -c '
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

data = Path("/data")
with tempfile.NamedTemporaryFile(dir=data, prefix="restore-", delete=False) as staged:
    shutil.copyfileobj(sys.stdin.buffer, staged)
staged_path = Path(staged.name)
try:
    with closing(sqlite3.connect(staged_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        print("Restore schema:", db.execute("SELECT max(version) FROM schema_version").fetchone()[0])
        print("Restore turns:", db.execute("SELECT count(*) FROM turns").fetchone()[0])
    previous = Path(tempfile.mkdtemp(dir=data, prefix="pre-restore-"))
    for name in ("maybee.db-wal", "maybee.db-shm", "maybee.db"):
        path = data / name
        if path.exists():
            path.rename(previous / name)
    staged_path.replace(data / "maybee.db")
finally:
    staged_path.unlink(missing_ok=True)
' < ./maybee-backup.db &&
docker compose up -d
```

Confirm the restore count matches the backup count, then confirm readiness. Run the following with `ADMIN_KEY` set to the deployed admin credential. Startup retention may lower the restored count. Confirm an expected session or turn via the authenticated API. A restored database can contain previously erased records. Reapply erasure requests before reopening traffic when restoring a backup that predates those requests.

```sh
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS -H "Authorization: Bearer ${ADMIN_KEY}" http://127.0.0.1:8000/api/health
```

## Rotate keys

1. Generate a new key using the first-start command. Add an entry with the same user ID and role alongside the old key.
2. Deploy the new configuration with `docker compose up -d --force-recreate app`. A process restart is required to load key changes. Compose must recreate the container to read changed `.env` values.
3. Verify the new key with `/api/me` and update clients or the scraper. Remove the old entry and recreate the container again.

After the service is ready, set `NEW_KEY` and `OLD_KEY` to the replacement and retired credentials and check both.

```sh
curl -s -o /dev/null -w '%{http_code}\n' -H "X-API-Key: $NEW_KEY" http://127.0.0.1:8000/api/me  # 200
curl -s -o /dev/null -w '%{http_code}\n' -H "X-API-Key: $OLD_KEY" http://127.0.0.1:8000/api/me  # 401
```

## Erase user data and manage retention

Set `USER_ID` to the target ID and `API_KEY` to the user's key or an authorized admin key, then send:

```sh
curl -fsS -X DELETE -H "X-API-Key: ${API_KEY}" \
  "http://127.0.0.1:8000/api/users/${USER_ID}/data"
```

Record the returned counts for `turns_deleted`, `user_deleted`, `sessions_deleted`, and `memberships_removed`. The operation removes the target's sent turns, memberships, creator references, and non-seed user row. Seed profiles are retained. Sessions left with no participants and their turns are removed. Surviving sessions can retain other users' turns. The server publishes rebuilt derived state, clears its text-related caches, and requests a WAL truncate checkpoint. A repeated request with no remaining eligible data returns zero counts. Backups, externally held copies, and configured API keys are outside the deletion. Remove a configured key separately if access should end.

Retention defaults to 90 days and runs at startup and about every six hours. Turns strictly older than the UTC cutoff expire, including seed turns. The purge also removes sessions without participants and their turns, and sessions created before the cutoff with no remaining turns, including old unused invitations. It leaves user profiles in SQLite. Set `MAYBEE_RETENTION_DAYS=0` and recreate the container to disable expiry. Expiry applies to the live store.

## Upgrade

Take a verified backup first and retain the previous image and configuration. Drain traffic before the final online backup if it needs to include every accepted turn. Keep traffic paused through the upgrade checks. Start the new build with `docker compose up --build -d`, check readiness and logs, and verify an authenticated request. Startup applies forward-only migrations before rebuilding state. For rollback across a schema change, use the previous image with its compatible pre-upgrade backup. Writes accepted after that backup require separate recovery.

## Troubleshooting

| Symptom | Check or action |
| --- | --- |
| `/readyz` returns 503 | Check the [readiness requirements and logs](#normal-operations), then retry. |
| Startup refuses missing or short keys | Check the [first-start key requirements](#prerequisites-and-first-start). |
| `Could not open maybee database at …` | Check the data path, permissions, free space, and volume mount. Empty, corrupt, unsupported, or missing previously initialized stores can fail startup. Preserve the database and sidecars for diagnosis and restore a verified backup when needed. |
| HTTP 429 or WebSocket rate-limit error | See [rate-limit handling](#normal-operations). The in-memory limiter returns 429 for new identities once 10,000 rate windows are live, counted by identity and budget. |
| Subtext falls back to templates | Check admin health for `subtext_ready` and inspect MLX warnings. After warm-up, busy generation, timeouts, guard rejections, and invalid output can count as fallbacks. `reply invents a fact` means a suggested reply introduced a numeric token, month name, or weekday absent from the supplied conversation. This pattern check covers those tokens only. |
| Slow rebuild | Compare duration logs, stored turns, and disk activity. Startup replays the full surviving history. Backdated catch-up can force a retry and then a fully locked pass. Ordinary retention and erasure can temporarily hold two sets of repositories in memory. |
| Embedding models missing offline | Check both local model directories under the configured FastEmbed cache and verify the shipped head is present. The native prefetch command in the README populates the cache when downloads are available. Rebuild or use an image with the bundled cache for offline operation. |
| Disk full | See [storage recovery and backup checks](#back-up-sqlite-online). |

## Deployment limits

Use a TLS-terminating reverse proxy for remote access. Forward normal HTTP and WebSocket upgrade traffic, preserving the request path, host, and authentication headers. Forward `X-Forwarded-For` and `X-Forwarded-Proto` from the trusted proxy and configure Uvicorn to trust only that proxy if it should use those values. Effective client IP affects requests without a matched key. Keep the proxy's body and WebSocket limits aligned with the app's and keep metrics private.

Keys are static environment variables. SQLite, WAL, and backups have no application-provided encryption at rest. CI builds and smoke-tests the image and audits dependencies. Image vulnerability scanning and publishing are pending. See the [deployment rule](ARCHITECTURE.md#deployment-and-configuration) and [threat model](THREAT_MODEL.md).
