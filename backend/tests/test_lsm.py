import pytest

from app.services.graphify import language_style_matching


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("I see the stars", "you see a moon", 1.0),
    ("I see you", "by the river", 0.0),
    ("", "", 1.0),
    ("I see you", "", 0.0),
    ("I see you", "I admire stars", 2 / 3),
])
def test_language_style_matching(first, second, expected):
    forward = language_style_matching(first, second)
    assert 0 <= forward <= 1
    assert forward == pytest.approx(expected)
    assert forward == language_style_matching(second, first)
