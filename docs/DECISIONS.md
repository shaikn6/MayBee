# Decisions

- 2026-11-28: The encoder defaults to a deterministic lexicon mock so the pipeline runs without model weights; MLX is opt-in and degrades to the mock on any error.
- 2026-11-28: Qdrant runs in memory (no Docker needed); graph storage sits behind a repository class so Neo4j or Memgraph can replace NetworkX.
- 2026-11-28: Every color carries both `css` (oklch) and `hex`, because the Cytoscape canvas cannot parse oklch.
- **2026-11-29** — Apply velocity quarantine only for high-vulnerability viewers and preserve global mirroring exclusions. Blend a deterministic, depth-weighted spectral embedding into match scores at 10% and expose aligned turn-style symmetry in the conversation graph.
- **2026-11-29** — Store per-turn detector features and include reply and partner counts in alerts. Select mirroring and velocity thresholds on simulated calibration seeds by maximizing recall under a 5% false-positive cap per negative family. Record results on disjoint seeds in [the detector report](../backend/ml/reports/detectors.md). Synthetic results leave live-user false-positive rates unmeasured.
