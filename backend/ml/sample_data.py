"""Deterministically sample GoEmotions text for labeling."""
import json
import random
import sys
from pathlib import Path

SEED = 20261129
N_TRAIN, N_EVAL = 3600, 400


def sample_data(out, train_only=False):
    from datasets import Dataset, config, load_dataset

    if train_only:
        cache = config.HF_DATASETS_CACHE / "google-research-datasets___go_emotions" / "simplified"
        shards = sorted(cache.glob("*/*/go_emotions-train.arrow"))
        if not shards:
            raise FileNotFoundError(f"Missing cached GoEmotions training split in {cache}")
        splits = [(Dataset.from_file(str(shards[-1])), "train", N_TRAIN)]
    else:
        dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
        splits = [(dataset["train"], "train", N_TRAIN), (dataset["validation"], "eval", N_EVAL)]
    for split, name, n in splits:
        rows = [(row["id"], row["text"]) for row in split
                if 20 <= len(row["text"]) <= 280]
        random.Random(SEED).shuffle(rows)
        with (Path(out) / f"{name}_unlabeled.jsonl").open("w") as output:
            for row_id, text in rows[:n]:
                output.write(json.dumps({"id": row_id, "text": text}) + "\n")
        print(name, min(n, len(rows)))


def training_texts(out):
    path = Path(out) / "train_unlabeled.jsonl"
    if not path.exists():
        sample_data(out, train_only=True)
    with path.open() as source:
        return {row["id"]: row["text"] for row in map(json.loads, source)}


if __name__ == "__main__":
    sample_data(sys.argv[1] if len(sys.argv) > 1 else "data")
