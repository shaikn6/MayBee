# Threat model

The service accepts untrusted HTTP requests and WebSocket messages. Message text, attributed tokens, conversation graphs, and generated replies may contain sensitive personal data. User profiles, match results, API keys, deletion authority, and service availability also need protection.

## Trust boundaries

- The browser and other API clients are untrusted. The server derives production identity and role from the credential and checks permissions before accessing protected data.
- The backend trusts its configuration, local model files, static build directory, and SQLite volume. Operators control the TLS and proxy boundary.
- Local model output crosses into API responses as advisory text. The application validates generated reply shapes and the frontend renders them as text.

## Threats and existing mitigations

| Threat | Mitigation |
| --- | --- |
| Impersonating a sender | Each API key maps to one user. The server compares SHA-256 digests in constant time. Non-admin spoofing returns 403 and the server sets the production sender from the key. |
| Guessing a session ID to read or add messages | SQLite stores session membership. Session creation requires the invitee to be visible to the caller and grants both participants access before either writes a turn. Hidden and unknown invitees receive identical 404 responses, preventing an existence oracle. A non-admin needs membership to read the conversation graph or append. The membership check and append share a lock. |
| Reading unrelated data | Matches are caller-scoped, and candidate profiles expose only user ID, name, color, and flag. The user list and global network share the matcher’s visibility filter. The global network exposes topology without message text. Non-admin alert responses are limited to alerts involving the caller. |
| Deleting another user's data | The deletion dependency requires ownership or admin access. Erasure removes the user’s turns, memberships, and creator references. It removes sessions with no remaining participants and their turns. Seed profiles remain available. Retention expires old turns, old sessions with no remaining turns, and sessions with no participants. Both operations rebuild derived state and clear text-related caches. |
| Maintenance delaying requests | Retention and deletion replay existing turns from a SQLite WAL snapshot outside the request lock. Requests use the published graph during replay. Catch-up and publication take the lock, and the WAL checkpoint runs after release. |
| Oversized or repeated requests | Byte limits precede HTTP parsing and WebSocket JSON parsing. Separate sliding windows limit read and analyze traffic. ID and text constraints bound model inputs. Production timestamps come from the server. |
| Revealing internals or sensitive text | Generic errors omit exception and validation details. Logs use request IDs, route templates, statuses, timings, and hashed user IDs. Every production metrics request requires an admin API key. Configure Prometheus to send the key in the `Authorization` header as a bearer token. Metrics are open in dev. |
| Browser exposure | Explicit CORS origins, CSP, denial of framing and browser device permissions, and API `Cache-Control: no-store` reduce browser exposure. The UI keeps its key in tab-scoped session storage. |

## Not mitigated

- SQLite, WAL files, and backups have no encryption at rest from this app. Deletion operates on the live store and its derived state.
- Rate limiting is per process and in memory. It resets on restart and provides no distributed quota, bandwidth limit, durable storage quota, or proxy-level protection against connection exhaustion.
- API keys are static and have no automatic rotation or expiration. A leaked key grants its configured privileges until replaced. Session storage is readable by same-origin scripts.
- The deployment edge handles TLS.
- Match scores, alerts, and LLM output are advisory. They can be wrong or reflect manipulated conversation inputs.
- The global topology intentionally reveals relationships between pseudonymous user IDs.
