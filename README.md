# maybee

Local-first prototype of a conversational co-pilot (**maybe**) and a graph- and embedding-based matchmaker (**maybee**).

- **Chromatic encoder:** every message gets an OKLCH color. Hue is the pragmatic intent (curiosity 210, empathy 145, vulnerability 320, deflection 45, dominance 15, mirroring 280), chroma is urgency, lightness is authenticity against the sender's own baseline. Trigger words carry their own colors.
- **Graphify:** NetworkX conversation graph (edges weighted by Language Style Matching) and a user interaction graph, served as Cytoscape.js JSON.
- **Agents:** two LangGraph workflows (`maybe` co-pilot, `maybee` matcher) behind FastAPI. Qdrant runs in memory.

## Run

```bash
./start.sh
```

Opens the UI at http://localhost:5173 (API on :8000). The first run creates the Python venv and installs npm packages. No model weights are needed: the encoder defaults to a deterministic mock. Set `MAYBEE_LLM=mlx` to try an MLX model (falls back to the mock on any error).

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
