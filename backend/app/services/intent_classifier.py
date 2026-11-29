import json
import os
import re
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np

INTENT_LABELS = ["curiosity", "empathy", "vulnerability", "deflection", "dominance", "other"]
MAX_OCCLUSION_SPANS = 48

MODEL = "BAAI/bge-small-en-v1.5"
HEAD = Path(__file__).resolve().parents[1] / "models" / "intent_head"
DEFAULT_CACHE = Path(__file__).resolve().parents[3] / ".models" / "fastembed"
WORDS = re.compile(r"\w+(?:['’]\w+)*")


@lru_cache(maxsize=None)
def _load_embedding_model(model_name, cache_dir):
    from fastembed import TextEmbedding

    try:
        return TextEmbedding(model_name, cache_dir=cache_dir, local_files_only=True,
                             threads=2, cuda=False, lazy_load=True)
    except Exception as exc:
        raise RuntimeError(f"Could not load local embedding model {model_name} from {cache_dir}") from exc


class ConcatenatedEmbedding:
    def __init__(self, models):
        self.models = models

    def embed(self, texts, **kwargs):
        texts = list(texts)
        for vectors in zip(*(model.embed(texts, **kwargs) for model in self.models), strict=True):
            yield np.concatenate(vectors)


@lru_cache(maxsize=None)
def _concatenated_model(model_names, cache_dir):
    return ConcatenatedEmbedding(tuple(_load_embedding_model(name, cache_dir) for name in model_names))


def embedding_model(model_name=MODEL):
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH", str(DEFAULT_CACHE))
    if "+" in model_name:
        return _concatenated_model(tuple(model_name.split("+")), cache_dir)
    return _load_embedding_model(model_name, cache_dir)


def _abstention_mask(probabilities, classes, threshold):
    return probabilities[..., classes != "other"].max(axis=-1) < threshold


def labels_from_probabilities(probabilities, classes, abstain_threshold=None):
    labels = classes[probabilities.argmax(axis=1)]
    if abstain_threshold is not None:
        labels[_abstention_mask(probabilities, classes, abstain_threshold)] = "other"
    return labels


class IntentClassifier:
    def __init__(self, model, coef, intercept, classes, temperature, abstain_threshold=None):
        self.model = model
        self.coef = coef
        self.intercept = intercept
        self.classes = classes
        self.temperature = temperature
        self.abstain_threshold = abstain_threshold

    @classmethod
    def load(cls):
        try:
            metadata = json.loads(HEAD.with_suffix(".json").read_text())
            with np.load(HEAD.with_suffix(".npz"), allow_pickle=False) as head:
                params = {key: head[key] for key in ("coef", "intercept", "classes", "temperature")}
        except FileNotFoundError as exc:
            raise RuntimeError("Missing intent classifier head. Run backend/ml/train.py.") from exc
        return cls(embedding_model(metadata["embedding_model"]), **params,
                   abstain_threshold=metadata.get("abstain_threshold"))

    def embed(self, texts) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.empty((0, self.coef.shape[1]), dtype=np.float32)
        return np.stack(list(self.model.embed(texts)))

    def _probabilities(self, embeddings):
        logits = (embeddings @ self.coef.T + self.intercept) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        return weights / weights.sum(axis=1, keepdims=True)

    def predict_proba(self, texts) -> np.ndarray:
        return self._probabilities(self.embed(texts))

    def decide(self, probabilities) -> tuple[str, bool]:
        abstained = self.abstain_threshold is not None and bool(
            _abstention_mask(probabilities, self.classes, self.abstain_threshold)
        )
        label = "other" if abstained else str(self.classes[probabilities.argmax()])
        return label, abstained

    def predict_label(self, text) -> str:
        return self.decide(self.predict_proba([text])[0])[0]

    def predict_labels(self, texts) -> np.ndarray:
        return labels_from_probabilities(self.predict_proba(texts), self.classes, self.abstain_threshold)

    def attribute(self, text, top_k=5, *, probabilities=None) -> list[tuple[int, int, str, float]]:
        words = list(WORDS.finditer(text))
        if not words or top_k <= 0:
            return []
        original = self.predict_proba([text])[0] if probabilities is None else probabilities
        label = original.argmax()
        span_size = ceil(len(words) / MAX_OCCLUSION_SPANS)
        spans = [(words[i].start(), words[min(i + span_size, len(words)) - 1].end())
                 for i in range(0, len(words), span_size)]
        masked = [text[:start] + text[end:] for start, end in spans]
        masked_probabilities = self.predict_proba(masked)
        drops = np.clip(original[label] - masked_probabilities[:, label], 0, 1)
        peak = drops.max()
        if peak == 0:
            return []
        ranked = sorted(zip(spans, drops / peak), key=lambda item: -item[1])
        return [(start, end, text[start:end], float(weight))
                for (start, end), weight in ranked[:top_k] if weight >= 0.05]
