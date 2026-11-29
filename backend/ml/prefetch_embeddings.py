"""Populate the FastEmbed cache from the classifier head metadata."""

import json
import os
from pathlib import Path

from fastembed import TextEmbedding

BACKEND = Path(__file__).resolve().parents[1]


def main():
    metadata = json.loads((BACKEND / "app/models/intent_head.json").read_text())
    # Keep the cache path and model options in sync with app/services/intent_classifier.py.
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH", str(BACKEND.parent / ".models/fastembed"))
    for name in metadata["embedding_model"].split("+"):
        print(f"Caching {name} in {cache_dir}", flush=True)
        model = TextEmbedding(name, cache_dir=cache_dir, threads=2, cuda=False)
        next(model.embed(["Embedding cache verification"]))


if __name__ == "__main__":
    main()
