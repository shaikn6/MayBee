"""Fit the selected intent head using only labeled training rows."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sample_data import N_TRAIN, training_texts
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EMB_CACHE = HERE.parents[1] / ".models" / "emb_cache"
sys.path.insert(0, str(HERE.parent))

from app.services.intent_classifier import HEAD, INTENT_LABELS, MODEL, embedding_model  # noqa: E402


def training_rows():
    texts = training_texts(DATA)
    with (DATA / "train_labels.jsonl").open() as source:
        labels = {row["id"]: row["label"] for row in map(json.loads, source)}
    y = np.array(list(labels.values()))
    assert len(y) == N_TRAIN
    assert set(y) == set(INTENT_LABELS)
    return [texts[row_id] for row_id in labels], y


def training_embeddings(model_name, texts):
    if "+" in model_name:
        parts = [training_embeddings(name, texts) for name in model_name.split("+")]
        return np.concatenate(parts, axis=1)

    digest = hashlib.sha256(json.dumps([model_name, texts]).encode()).hexdigest()
    short_name = model_name.rsplit("/", 1)[-1]
    path = EMB_CACHE / f"{short_name}-{digest}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)

    print(f"Embedding {len(texts)} training texts with {model_name}", flush=True)
    vectors = np.stack(list(embedding_model(model_name).embed(texts, batch_size=64)))
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=EMB_CACHE, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            np.save(temporary, vectors, allow_pickle=False)
            temporary.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return vectors


def fit_head(x, y, c, class_weight):
    return LogisticRegression(C=c, class_weight=class_weight, max_iter=1000).fit(x, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="FastEmbed name or names joined with +")
    parser.add_argument("--C", type=float, default=1)
    parser.add_argument("--class-weight", choices=("balanced", "none"), default="balanced")
    parser.add_argument("--abstain-threshold", type=float)
    args = parser.parse_args()
    if args.abstain_threshold is not None and not 0 <= args.abstain_threshold <= 1:
        parser.error("--abstain-threshold must be between 0 and 1")

    texts, y = training_rows()
    x = training_embeddings(args.model, texts)
    head = fit_head(x, y, args.C, None if args.class_weight == "none" else args.class_weight)
    # Match the uncalibrated probabilities used to select the abstain threshold.
    temperature = 1.0
    HEAD.parent.mkdir(parents=True, exist_ok=True)
    np.savez(HEAD.with_suffix(".npz"), coef=head.coef_, intercept=head.intercept_,
             classes=head.classes_, temperature=temperature)
    HEAD.with_suffix(".json").write_text(json.dumps({
        "embedding_model": args.model,
        "C": args.C,
        "class_weight": args.class_weight,
        "abstain_threshold": args.abstain_threshold,
        "n_train": len(y),
        "class_counts": dict(Counter(y)),
        "temperature": temperature,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
    }, indent=2) + "\n")
    print(f"Fitted {args.model} on {len(y)} rows (C={args.C:g}, class_weight={args.class_weight}, "
          f"abstain_threshold={args.abstain_threshold})")


if __name__ == "__main__":
    main()
