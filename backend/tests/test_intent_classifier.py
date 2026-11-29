from datetime import UTC, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas import UtteranceTelemetry
from app.services.chromatic_encoder import HUES, MIN_CHROMA, ChromaticEncoder
from app.services.intent_classifier import IntentClassifier

THANKS = "Thank you so much for helping me. I really appreciate your kindness."
NEUTRAL = "The library closes at six on Fridays."
COMMAND = "Stop talking and do exactly what I told you to do. Now!"


@pytest.fixture(scope="module")
def classifier():
    return IntentClassifier.load()


def test_probabilities(classifier):
    texts = [THANKS, COMMAND]
    probabilities = classifier.predict_proba(texts)
    assert probabilities.shape == (2, 6)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(probabilities, classifier.predict_proba(texts))
    empathy, dominance = [list(classifier.classes).index(label)
                          for label in ("empathy", "dominance")]
    assert probabilities[0, empathy] > probabilities[0, dominance]
    assert probabilities[1, dominance] > probabilities[1, empathy]


def test_single_and_batch_embeddings_agree(classifier):
    texts = [NEUTRAL, THANKS, COMMAND]
    singles = np.stack([classifier.embed([text])[0] for text in texts])
    batch = classifier.embed(texts)
    cosine = (singles * batch).sum(axis=1) / (
        np.linalg.norm(singles, axis=1) * np.linalg.norm(batch, axis=1)
    )
    np.testing.assert_allclose(cosine, 1.0, rtol=0, atol=1e-4)


def test_classifier_mutes_neutral_chroma():
    encoder = ChromaticEncoder(mode="classifier")
    now = datetime.now(UTC)
    neutral = encoder.encode("chroma-test", "test", NEUTRAL, now, 0.75, mirror_score=0.5)
    empathic = encoder.encode("chroma-test", "test", THANKS, now, 0.75)
    text_intents = {key: score for key, score in neutral.intent_scores.items() if key != "mirroring"}
    assert neutral.intent_label == max(text_intents, key=text_intents.__getitem__)
    assert neutral.chroma_urgency == 0
    assert neutral.color.c == MIN_CHROMA
    assert not neutral.tokens
    assert empathic.intent_label == "empathy"
    assert empathic.color.c > MIN_CHROMA
    assert empathic.tokens


def test_attribution(classifier):
    attribution = classifier.attribute(THANKS)
    assert 1 <= len(attribution) <= 5
    assert max(weight for *_, weight in attribution) == 1
    for start, end, word, weight in attribution:
        assert THANKS[start:end] == word
        assert 0.05 <= weight <= 1


def test_classifier_chat(monkeypatch):
    monkeypatch.setenv("MAYBEE_ENCODER", "classifier")
    monkeypatch.setenv("MAYBEE_SUBTEXT", "template")
    with TestClient(create_app()) as client:
        assert client.get("/api/health").json() == {
            "status": "ok", "llm": "mock", "encoder": "classifier",
            "subtext": "template", "subtext_fallbacks": 0, "subtext_ready": True,
            "store": "ok", "turns": 40,
        }
        oversized = client.post("/api/chat/analyze", json={
            "session_id": "classifier-test", "sender_id": "test", "text": "x" * 3000,
        })
        assert oversized.status_code == 422

        response = client.post("/api/chat/analyze", json={
            "session_id": "classifier-test", "sender_id": "test",
            "text": THANKS,
        })
        assert response.status_code == 200
        telemetry = UtteranceTelemetry.model_validate(response.json()["telemetry"])
        assert set(telemetry.intent_scores) == set(HUES)
        assert sum(telemetry.intent_scores.values()) == pytest.approx(1)
        assert telemetry.intent_scores["mirroring"] == 0
        assert telemetry.tokens
        assert not telemetry.abstained

        def mirroring(sender, text):
            response = client.post("/api/chat/analyze", json={
                "session_id": "classifier-test", "sender_id": sender, "text": text,
            })
            assert response.status_code == 200
            return response.json()["telemetry"]["intent_scores"]["mirroring"]

        assert mirroring("test", COMMAND) == 0
        assert mirroring("other", COMMAND) == pytest.approx(0.5)
        assert mirroring("other", COMMAND) == pytest.approx(0.5)


def test_abstention_uses_strict_non_other_threshold(monkeypatch):
    classifier = IntentClassifier(None, None, None, np.array(["empathy", "other", "vulnerability"]),
                                  1, abstain_threshold=0.5)
    probabilities = np.array([[0.45, 0.35, 0.20], [0.50, 0.30, 0.20], [0.20, 0.60, 0.20]])
    monkeypatch.setattr(classifier, "predict_proba", lambda texts: probabilities)
    texts = ["low confidence", "at threshold", "ordinary other"]
    np.testing.assert_array_equal(classifier.predict_labels(texts), ["other", "empathy", "other"])
    classifier.abstain_threshold = None
    np.testing.assert_array_equal(classifier.predict_labels(texts), ["empathy", "empathy", "other"])


def test_load_reads_embedding_and_abstention_metadata(tmp_path, monkeypatch):
    import json

    from app.services import intent_classifier

    head = tmp_path / "intent_head"
    head.with_suffix(".json").write_text(json.dumps({
        "embedding_model": "example/first+example/second",
        "abstain_threshold": 0.3,
    }))
    np.savez(head.with_suffix(".npz"), coef=[[1], [0]], intercept=[0, 0],
             classes=["empathy", "other"], temperature=1)
    monkeypatch.setattr(intent_classifier, "HEAD", head)
    monkeypatch.setattr(intent_classifier, "embedding_model", lambda name: name)
    classifier = IntentClassifier.load()
    assert classifier.model == "example/first+example/second"
    assert classifier.abstain_threshold == 0.3


def test_concatenated_embedding_preserves_order_and_forwards_batch_size():
    from app.services.intent_classifier import ConcatenatedEmbedding

    class Embedding:
        def __init__(self, offset):
            self.offset = offset

        def embed(self, texts, *, batch_size):
            assert batch_size == 64
            for text in texts:
                yield np.array([self.offset + len(text)])

    model = ConcatenatedEmbedding((Embedding(10), Embedding(20)))
    np.testing.assert_array_equal(list(model.embed(iter(["a", "bb"]), batch_size=64)),
                                  [[11, 21], [12, 22]])
