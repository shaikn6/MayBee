# maybee

Local-first prototype of a conversational co-pilot (**maybe**) and a graph- and embedding-based matchmaker (**maybee**).

- **Chromatic encoder:** every message gets an OKLCH color. Hue is the pragmatic intent (curiosity 210, empathy 145, vulnerability 320, deflection 45, dominance 15, mirroring 280), chroma is urgency, lightness is authenticity against the sender's own baseline. Trigger words carry their own colors.
- **Graphify:** NetworkX conversation graph (edges weighted by Language Style Matching) and a user interaction graph, served as Cytoscape.js JSON.
- **Agents:** two LangGraph workflows (`maybe` co-pilot, `maybee` matcher) behind FastAPI. Qdrant runs in memory.

## Run

```bash
./start.sh
```

Opens the UI at http://127.0.0.1:5173 (API on :8000). The first run creates the Python venv and installs npm packages. The encoder uses the classifier when its local head and embedding model are available and logs a warning when it falls back to mock. Set `MAYBEE_ENCODER=mock` to select mock explicitly. With the optional MLX requirements, set `MAYBEE_SUBTEXT=mlx` and point `MAYBEE_MLX_MODEL` to a local model directory to generate subtext and suggested replies.

## Test

```bash
cd backend && .venv/bin/python -m pytest -q
cd ../frontend && npm run build
```

## Seed personas

`u_ada`, `u_ben`, `u_cleo`, `u_dev`, and `u_mira`, a subtle manipulative mirror that the asymmetric-mirroring detector flags and the matcher excludes.

API shapes: see [CONTRACT.md](CONTRACT.md).

## Safety

- **Asymmetric mirroring** flags users who rapidly converge on a partner's style and track their chroma while varying their style across partners. The matcher excludes those users for every viewer.
- **Velocity quarantine** flags a burst of high-chroma replies across several partners. The matcher hides quarantined candidates from viewers with high mean vulnerability scores. The user network outlines users flagged by either safeguard.

## License

MIT
