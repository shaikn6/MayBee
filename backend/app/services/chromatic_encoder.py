from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from app.schemas import OKLCHColor, UtteranceTelemetry

MIN_CHROMA = 0.02
MAX_CHROMA = 0.32

HUES = dict(curiosity=210, empathy=145, vulnerability=320,
            deflection=45, dominance=15, mirroring=280)
LEXICON = {
    "curiosity": {"how", "why", "wonder", "curious", "explore", "what"},
    "empathy": {"understand", "care", "support", "hear", "kind", "together"},
    "vulnerability": {"afraid", "hurt", "lonely", "scared", "honestly", "worried"},
    "deflection": {"anyway", "whatever", "fine", "irrelevant", "technically", "depends"},
    "dominance": {"must", "now", "decide", "stop", "obey", "urgent"},
    "mirroring": {"exactly", "same", "likewise", "identical", "echo", "agreed"},
}
WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def oklch_to_hex(l: float, c: float, h: float) -> str:
    a = c * math.cos(math.radians(h))
    b = c * math.sin(math.radians(h))
    x = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3
    y = (l - 0.1055613458 * a - 0.0638541728 * b) ** 3
    z = (l - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = (
        4.0767416621 * x - 3.3077115913 * y + 0.2309699292 * z,
        -1.2684380046 * x + 2.6097574011 * y - 0.3413193965 * z,
        -0.0041960863 * x - 0.7034186147 * y + 1.7076147010 * z,
    )
    srgb = [12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
            for v in linear]
    return "#" + "".join(f"{round(255 * min(1, max(0, v))):02x}" for v in srgb)


def make_color(intent: str, urgency: float, authenticity: float) -> OKLCHColor:
    from app.schemas import OKLCHColor

    l = round(0.35 + 0.50 * min(1, max(0, authenticity)), 3)
    c = round(MIN_CHROMA + (MAX_CHROMA - MIN_CHROMA) * min(1, max(0, urgency)), 3)
    h = HUES[intent]
    return OKLCHColor(l=l, c=c, h=h, css=f"oklch({l:g} {c:g} {h})",
                      hex=oklch_to_hex(l, c, h))


class ChromaticEncoder:
    def __init__(self):
        self.backend = "mock"
        if os.getenv("MAYBEE_LLM") == "mlx":
            try:
                from mlx_lm import generate, load

                # Require a local model so enabling MLX cannot trigger a download.
                path = os.environ["MAYBEE_MLX_MODEL"]
                if not os.path.isdir(path):
                    raise ValueError("Expected a local MLX model directory")
                self.model, self.tokenizer = load(path)
                self.generate = generate
                self.backend = "mlx"
            except Exception:
                logging.getLogger(__name__).warning("Could not initialize MLX. Using mock backend.", exc_info=True)

    def encode(self, session_id: str, sender_id: str, text: str,
               timestamp: datetime, authenticity: float) -> UtteranceTelemetry:
        from app.schemas import TokenAttribution, UtteranceTelemetry

        scores = dict.fromkeys(HUES, 1)
        scores["curiosity"] += text.count("?")
        hits = []
        for word in WORDS.finditer(text):
            for intent, lexicon in LEXICON.items():
                if word.group().lower() in lexicon:
                    scores[intent] += 2
                    hits.append((word, intent))
        if self.backend == "mlx":
            try:
                prompt = f"Classify the message. Return one JSON string from {list(HUES)}. Message: {text}"
                intent = json.loads(self.generate(self.model, self.tokenizer,
                                                  prompt=prompt, max_tokens=16, verbose=False))
                scores[intent] += sum(scores.values())
            except Exception:
                self.backend = "mock"
        intent = max(scores, key=scores.__getitem__)
        total = sum(scores.values())
        urgency = min(1.0, 0.10 + 0.17 * (text.count("!") + text.count("?"))
                      + 0.08 * len(hits))
        turn_id = str(uuid4())
        return UtteranceTelemetry(
            turn_id=turn_id, embedding_id=turn_id, session_id=session_id, sender_id=sender_id,
            timestamp=timestamp, text=text, intent_label=intent,
            intent_scores={key: value / total for key, value in scores.items()},
            chroma_urgency=urgency, authenticity=authenticity,
            color=make_color(intent, urgency, authenticity),
            tokens=[
                TokenAttribution(token=word.group(), start=word.start(), end=word.end(),
                                 intent=label, weight=1,
                                 color=make_color(label, urgency, authenticity))
                for word, label in hits
            ],
        )
