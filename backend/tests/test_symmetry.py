from types import SimpleNamespace

from app.services.graphify import conversation_symmetry


def test_conversation_symmetry():
    first = ("I see you", "we know")
    unrelated = ("under the bridge", "by a river")
    for second, expected in ((first, 1), (unrelated, 0)):
        turns = [SimpleNamespace(sender_id=sender, text=text)
                 for pair in zip(first, second) for sender, text in zip(("a", "b"), pair)]
        score = conversation_symmetry(turns)
        assert 0 <= score <= 1
        assert abs(score - expected) < 0.1
