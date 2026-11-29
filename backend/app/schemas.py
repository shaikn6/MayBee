from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.services.chromatic_encoder import MAX_CHROMA, MIN_CHROMA
from app.settings import ID_PATTERN


class OKLCHColor(BaseModel):
    l: float = Field(ge=0.35, le=0.85)  # noqa: E741 (OKLCH API field)
    c: float = Field(ge=MIN_CHROMA, le=MAX_CHROMA)
    h: float = Field(ge=0, le=360)
    css: str
    hex: str


class TokenAttribution(BaseModel):
    token: str
    start: int
    end: int
    intent: str
    weight: float = Field(ge=0, le=1)
    color: OKLCHColor


class UtteranceTelemetry(BaseModel):
    turn_id: str
    session_id: str
    sender_id: str
    text: str
    timestamp: datetime
    intent_label: str
    intent_scores: dict[str, float]
    abstained: bool = False
    color: OKLCHColor
    chroma_urgency: float
    authenticity: float = Field(ge=0, le=1)
    tokens: list[TokenAttribution]
    embedding_id: str


class GraphEdgeMetrics(BaseModel):
    latency_s: float
    semantic_shift: float = Field(ge=0, le=1)
    lsm: float = Field(ge=0, le=1)
    weight: float


class Subtext(BaseModel):
    breakdown: str
    suggested_replies: tuple[str, str, str]
    mirroring_warning: str | None = None
    writer: Literal["template", "mlx"] = "template"


class Alert(BaseModel):
    type: Literal["asymmetric_mirroring", "velocity_quarantine"] = "asymmetric_mirroring"
    user_id: str
    target_id: str
    severity: float = Field(ge=0, le=1)
    detail: str
    evidence: str | None = None


ResourceID = Annotated[str, Field(pattern=ID_PATTERN)]


class CreateSession(BaseModel):
    with_user: ResourceID


class ChatMessage(BaseModel):
    session_id: ResourceID
    sender_id: ResourceID
    text: str = Field(min_length=1, max_length=2000)
    timestamp: datetime | None = None
