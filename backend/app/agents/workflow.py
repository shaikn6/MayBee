from datetime import UTC, datetime
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.schemas import ChatMessage, UtteranceTelemetry
from app.services.graphify import language_style_matching
from app.services.structural import structural_similarity
from app.services.subtext import SubtextContext

PSYCHO_WEIGHT = 0.63
NETWORK_WEIGHT = 0.27
STRUCTURAL_WEIGHT = 0.10
VULNERABILITY_THRESHOLD = 0.25
LSM_FLOOR = 0.8
MIRROR_MASS_CAP = 0.5


class ChatState(TypedDict, total=False):
    message: ChatMessage
    timestamp: datetime
    telemetry: UtteranceTelemetry
    context: SubtextContext
    mirroring_warning: str | None
    graph: dict


class MatchState(TypedDict, total=False):
    user_id: str
    profile: dict[str, float]
    candidates: list
    ranked: list
    result: dict


def last_counterpart(session_turns, sender_id):
    return next((turn for turn in reversed(session_turns) if turn.sender_id != sender_id), None)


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
        previous = last_counterpart(graphs.sessions.get(message.session_id, ()), message.sender_id)
        mirror_score = 0.0
        if previous is not None:
            lsm = language_style_matching(previous.text, message.text)
            mirror_score = min(1.0, max(0.0, (lsm - LSM_FLOOR) / (1 - LSM_FLOOR))) * MIRROR_MASS_CAP
        return {"telemetry": encoder.encode(message.session_id, message.sender_id,
                                            message.text, state["timestamp"], authenticity,
                                            mirror_score=mirror_score)}

    def update_conversation_graph(state):
        turn = state["telemetry"]
        graphs.add_turn(turn)
        vectors.save_profile(turn.sender_id, graphs.intent_profile(turn.sender_id))
        return {"graph": graphs.cytoscape(turn.session_id)}

    def analyze_subtext(state):
        turn = state["telemetry"]
        session = graphs.sessions[turn.session_id]
        previous = last_counterpart(session, turn.sender_id)
        sender_turns = []
        counterparts = set()
        alerted_counterparts = {
            alert.user_id for alert in graphs.alerts
            if alert.type == "asymmetric_mirroring" and alert.target_id == turn.sender_id
        }
        for entry in reversed(session):
            if entry.sender_id == turn.sender_id:
                if len(sender_turns) < 6:
                    sender_turns.append(entry.text)
            elif entry.sender_id in alerted_counterparts:
                counterparts.add(entry.sender_id)
            if len(sender_turns) == 6 and (counterparts or not alerted_counterparts):
                break

        tokens = sorted(turn.tokens, key=lambda token: -token.weight)
        trigger_words = tuple(dict.fromkeys(token.token for token in tokens))[:3]
        context = SubtextContext(tuple(reversed(sender_turns)),
                                 previous.text if previous is not None else None, trigger_words)
        warning = None
        if counterparts:
            warning = (
                "This person’s style shifted quickly toward yours. "
                "Treat it as a signal to slow down and leave room for uncertainty."
            )
        return {"context": context, "mirroring_warning": warning}

    def complementary_search(state):
        user = state["user_id"]
        scores = graphs.intent_profile(user)
        return {"profile": scores,
                "candidates": [(other, score) for other, score in vectors.complementary(scores)
                               if other != user]}

    def structural_compatibility(state):
        user = state["user_id"]
        embeddings = graphs.structural_embeddings()
        ranked = []
        for other, score in state["candidates"]:
            structure = graphs.compatibility(user, other)
            similarity = structural_similarity(embeddings, user, other)
            ranked.append(dict(user_id=other, name=graphs.network.nodes[other]["name"],
                               score=round(PSYCHO_WEIGHT * score + NETWORK_WEIGHT * structure
                                           + STRUCTURAL_WEIGHT * similarity, 4),
                               reasons=["Complementary communication profile",
                                        f"Network compatibility {structure:.0%}",
                                        f"Structural similarity {similarity:.0%}"]))
        return {"ranked": sorted(ranked, key=lambda entry: -entry["score"])}

    def filter_flagged(state):
        matches, excluded = [], []
        vulnerable = state["profile"]["vulnerability"] >= VULNERABILITY_THRESHOLD
        alerted_users = {alert.user_id for alert in graphs.alerts}
        flags_by_user = {user: graphs.alert_types(user) for user in alerted_users}
        for entry in state["ranked"]:
            flags = flags_by_user.get(entry["user_id"], ())
            reason = None
            if "asymmetric_mirroring" in flags:
                reason = "Flagged for asymmetric mirroring"
            elif vulnerable and "velocity_quarantine" in flags:
                reason = "Velocity quarantine (protecting high-vulnerability profile)"
            if reason:
                excluded.append(dict(user_id=entry["user_id"], name=entry["name"],
                                     reason=reason))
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
