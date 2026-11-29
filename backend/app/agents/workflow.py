from datetime import UTC, datetime
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.schemas import ChatMessage, Subtext, UtteranceTelemetry

SUBTEXT_DESCRIPTIONS = {
    "curiosity": "The wording suggests interest in learning more.",
    "empathy": "The wording suggests an effort to understand or offer support.",
    "vulnerability": "The speaker may be sharing a worry or a difficult feeling.",
    "deflection": "The wording may be steering away from the topic.",
    "dominance": "The wording emphasizes direction or urgency.",
    "mirroring": "The wording emphasizes agreement or shared experience.",
}


class ChatState(TypedDict, total=False):
    message: ChatMessage
    timestamp: datetime
    telemetry: UtteranceTelemetry
    subtext: Subtext
    graph: dict


class MatchState(TypedDict, total=False):
    user_id: str
    candidates: list
    ranked: list
    result: dict


def build_workflows(encoder, graphs, vectors):
    def ingest_message(state):
        message = state["message"]
        timestamp = message.timestamp or datetime.now(UTC)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        return {"timestamp": timestamp}

    def chromatic_encode(state):
        message = state["message"]
        authenticity = graphs.authenticity(message.sender_id, message.text)
        return {"telemetry": encoder.encode(message.session_id, message.sender_id,
                                            message.text, state["timestamp"], authenticity)}

    def update_conversation_graph(state):
        turn = state["telemetry"]
        graphs.add_turn(turn)
        vectors.save_profile(turn.sender_id, graphs.intent_profile(turn.sender_id))
        return {"graph": graphs.cytoscape(turn.session_id)}

    def analyze_subtext(state):
        turn = state["telemetry"]
        warning = next((a.detail for a in graphs.alerts if a.user_id == turn.sender_id), None)
        return {"subtext": Subtext(
            breakdown=SUBTEXT_DESCRIPTIONS[turn.intent_label],
            suggested_replies=("Can you tell me more?", "What would help right now?",
                               "Here’s how I’m hearing it. Did I get that right?"),
            mirroring_warning=warning,
        )}

    def complementary_search(state):
        user = state["user_id"]
        scores = graphs.intent_profile(user)
        return {"candidates": [(other, score) for other, score in vectors.complementary(scores)
                               if other != user]}

    def structural_compatibility(state):
        user = state["user_id"]
        ranked = []
        for other, score in state["candidates"]:
            structure = graphs.compatibility(user, other)
            ranked.append(dict(user_id=other, name=graphs.network.nodes[other]["name"],
                               score=round(0.7 * score + 0.3 * structure, 4),
                               reasons=["Complementary communication profile",
                                        f"Network compatibility {structure:.0%}"]))
        return {"ranked": sorted(ranked, key=lambda entry: -entry["score"])}

    def filter_flagged(state):
        matches, excluded = [], []
        for entry in state["ranked"]:
            if graphs.flagged(entry["user_id"]):
                excluded.append(dict(user_id=entry["user_id"], name=entry["name"],
                                     reason="Flagged for asymmetric mirroring"))
            else:
                matches.append(entry)
        return {"result": dict(user_id=state["user_id"], matches=matches, excluded=excluded,
                               alerts=graphs.alerts)}

    maybe = StateGraph(ChatState)
    maybe.add_sequence([ingest_message, chromatic_encode, update_conversation_graph, analyze_subtext])
    maybe.add_edge(START, "ingest_message")
    maybe.add_edge("analyze_subtext", END)

    maybee = StateGraph(MatchState)
    maybee.add_sequence([complementary_search, structural_compatibility, filter_flagged])
    maybee.add_edge(START, "complementary_search")
    maybee.add_edge("filter_flagged", END)
    return maybe.compile(), maybee.compile()
