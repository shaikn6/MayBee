import re
from datetime import UTC, datetime

import pytest

from app.services.chromatic_encoder import ChromaticEncoder, make_color, oklch_to_hex


@pytest.mark.parametrize(("text", "intent", "hue"), [
    ("Wonder", "curiosity", 210),
    ("Support", "empathy", 145),
    ("Afraid", "vulnerability", 320),
    ("Anyway", "deflection", 45),
    ("Decide", "dominance", 15),
    ("Exactly", "mirroring", 280),
])
def test_intent_color_and_offsets(text, intent, hue, monkeypatch):
    monkeypatch.setenv("MAYBEE_LLM", "mock")
    message = f"🙂 {text}!"
    turn = ChromaticEncoder().encode("session", "sender", message, datetime.now(UTC), 0.6)
    assert (turn.intent_label, turn.color.h) == (intent, hue)
    assert re.fullmatch(r"#[0-9a-f]{6}", turn.color.hex)
    assert re.fullmatch(r"oklch\(0\.\d+ 0\.\d+ \d+\)", turn.color.css)
    token, = turn.tokens
    assert message[token.start:token.end] == token.token == text


def test_color_clamps_and_neutral_conversion():
    low, high = make_color("empathy", -1, -1), make_color("empathy", 2, 2)
    assert (low.l, low.c) == (0.35, 0.02)
    assert (high.l, high.c) == (0.85, 0.32)
    assert oklch_to_hex(0.5, 0, 0) == "#636363"
