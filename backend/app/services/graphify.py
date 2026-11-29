from collections import defaultdict
from functools import lru_cache

import networkx as nx
import numpy as np

from app.schemas import Alert, GraphEdgeMetrics
from app.services.chromatic_encoder import HUES, MAX_CHROMA, WORDS, make_color
from app.services.structural import structural_embeddings
from app.services.vectors import embedding

COLD_START_AUTHENTICITY = 0.75

FUNCTION_WORDS = (
    {"i", "me", "my", "we", "us", "our", "you", "your", "he", "she", "it", "they", "them"},
    {"a", "an", "the"},
    {"in", "on", "at", "for", "from", "with", "of", "to", "by", "under", "about"},
    {"and", "or", "but", "because", "if", "although", "while"},
    {"am", "is", "are", "was", "were", "be", "have", "has", "do", "does", "can", "could",
     "should", "would", "will", "must"},
    {"not", "never", "no"},
    {"very", "just", "really", "still", "also", "quite", "too", "almost"},
)
# Require four replies into the same style, strong chroma tracking, and a
# mean total-variation distance of at least 0.30 between partner styles.
MIN_REPLIES = 4
MAX_CONVERGENCE_SLOPE = -0.15  # Style distance lost per reply.
MIN_CHROMA_CORRELATION = 0.90
MIN_PARTNER_VARIATION = 0.30

# Require a burst across four partners to distinguish churn from an intense exchange.
VELOCITY_WINDOW_TURNS = 8
VELOCITY_WINDOW_SECONDS = 300
VELOCITY_MIN_PARTNERS = 4
VELOCITY_MIN_CHROMA = 0.20


@lru_cache
def style_vector(text):
    words = WORDS.findall(text.lower())
    values = np.array([sum(w in category for w in words) for category in FUNCTION_WORDS],
                      dtype=float) / max(1, len(words))
    values.setflags(write=False)
    return values


def language_style_matching(a, b):
    first, second = style_vector(a), style_vector(b)
    observed = (first + second) > 0
    if not observed.any():
        return 1.0
    scores = 1 - abs(first[observed] - second[observed]) / (first + second)[observed]
    return float(scores.mean())


def conversation_symmetry(turns):
    trajectories = defaultdict(list)
    for turn in turns:
        trajectories[turn.sender_id].append(turn.text)
    if len(trajectories) != 2:
        return 0.0
    first, second = trajectories.values()
    # Distinct texts with no function words provide no evidence of matching style.
    return sum(language_style_matching(a, b) for a, b in zip(first, second)
               if a == b or (style_vector(a) + style_vector(b)).any()) / max(len(first), len(second))


@lru_cache
def style_mix(text):
    values = style_vector(text)
    mix = values / (values.sum() or 1)
    mix.setflags(write=False)
    return mix


def style_distance(first, second):
    return float(abs(first - second).sum() / 2)


@lru_cache
def reply_style_distance(previous_text, reply_text):
    return style_distance(style_mix(previous_text), style_mix(reply_text))


def edge_weight(lsm):
    return 1 + 5 * lsm


def slope(values):
    return float(np.polyfit(np.arange(len(values)), values, 1)[0]) if len(values) > 1 else 0.0


def detect_mirroring(replies):
    partners = defaultdict(list)
    for (user, target), pairs in replies.items():
        partners[user].append(np.mean([style_mix(reply.text) for _, reply in pairs], axis=0))

    alerts = []
    for (user, target), pairs in replies.items():
        if len(pairs) < MIN_REPLIES or len(partners[user]) < 2:
            continue
        centers = np.array(partners[user])
        # Mean L1 deviation from the centroid, equal to TV between two partner styles.
        variation = float(np.abs(centers - centers.mean(axis=0)).sum(axis=1).mean())
        distances = [reply_style_distance(prev.text, reply.text)
                     for prev, reply in pairs]
        convergence = slope(distances)
        partner_styles = [style_mix(prev.text) for prev, _ in pairs]
        reply_styles = [style_mix(reply.text) for _, reply in pairs]
        partner_drift = sum(style_distance(a, b) for a, b in zip(partner_styles, partner_styles[1:]))
        reply_drift = sum(style_distance(a, b) for a, b in zip(reply_styles, reply_styles[1:]))
        before, after = zip(*[(p.color.c, r.color.c) for p, r in pairs])
        correlation = float(np.corrcoef(before, after)[0, 1]) if (
            np.ptp(before) and np.ptp(after)
        ) else 0.0
        if (convergence <= MAX_CONVERGENCE_SLOPE and reply_drift > partner_drift
                and correlation >= MIN_CHROMA_CORRELATION and variation >= MIN_PARTNER_VARIATION):
            alerts.append(Alert(user_id=user, target_id=target,
                                severity=min(1, -convergence * correlation + variation),
                                detail="Style rapidly converges toward this partner, chroma tracks theirs, and style varies across partners."))
    return alerts


def detect_velocity(user, network, histories, conversation):
    if user not in network:
        return None
    degree = network.degree[user]
    if degree < VELOCITY_MIN_PARTNERS:
        return None
    recent = sorted(histories.get(user, []), key=lambda turn: turn.timestamp)[-VELOCITY_WINDOW_TURNS:]
    if not recent:
        return None
    latest = recent[-1].timestamp
    window = [turn for turn in recent
              if (latest - turn.timestamp).total_seconds() <= VELOCITY_WINDOW_SECONDS]
    chroma = sum(turn.color.c for turn in window) / len(window)
    if chroma < VELOCITY_MIN_CHROMA:
        return None
    partners = {conversation.nodes[previous]["turn"].sender_id for turn in window
                for previous in conversation.predecessors(turn.turn_id)}
    partners.discard(user)
    if len(partners) < VELOCITY_MIN_PARTNERS:
        return None
    strongest = min(partners, key=lambda partner: (-network[user][partner]["depth"], partner))
    return Alert(type="velocity_quarantine", user_id=user, target_id=strongest,
                 severity=min(1.0, (degree / (len(network) - 1) + chroma / MAX_CHROMA) / 2),
                 detail=f"High mean chroma ({chroma:.2f}) across {len(partners)} recent partners.")

class GraphRepository:
    def __init__(self):
        self.conversation = nx.DiGraph()
        self.network = nx.Graph()
        self.sessions = defaultdict(list)
        self.histories = defaultdict(list)
        self.replies = defaultdict(list)
        self.alerts = []
        self._network_version = 0
        self._embedding_version = -1
        self._embeddings = {}

    def add_user(self, user_id, name, bio, color):
        if user_id not in self.network:
            self._network_version += 1
        self.network.add_node(user_id, name=name, bio=bio, color=color)

    def ensure_user(self, user_id, name=None, bio="", intent="curiosity", urgency=0):
        if user_id not in self.network:
            self.add_user(user_id, user_id if name is None else name, bio,
                          make_color(intent, urgency, COLD_START_AUTHENTICITY))

    def intent_profile(self, user_id: str) -> dict[str, float]:
        history = self.histories.get(user_id, [])
        count = max(1, len(history))
        return {intent: sum(turn.intent_scores[intent] for turn in history) / count
                for intent in HUES}

    def authenticity(self, sender, message):
        history = self.histories.get(sender)
        if not history:
            return COLD_START_AUTHENTICITY
        baseline = np.mean([style_mix(turn.text) for turn in history], axis=0)
        return 1 - style_distance(baseline, style_mix(message))

    def add_turn(self, turn):
        session = self.sessions[turn.session_id]
        self.conversation.add_node(turn.turn_id, turn=turn)
        if session:
            previous = session[-1]
            lsm = language_style_matching(previous.text, turn.text)
            similarity = np.dot(embedding(previous.text), embedding(turn.text))
            metrics = GraphEdgeMetrics(
                latency_s=(turn.timestamp - previous.timestamp).total_seconds(),
                semantic_shift=float(np.clip((1 - similarity) / 2, 0, 1)),
                lsm=lsm, weight=edge_weight(lsm),
            )
            self.conversation.add_edge(previous.turn_id, turn.turn_id, metrics=metrics)
            if previous.sender_id != turn.sender_id:
                self._update_network(previous, turn)
        session.append(turn)
        self.histories[turn.sender_id].append(turn)
        velocity = detect_velocity(turn.sender_id, self.network, self.histories, self.conversation)
        for index, alert in enumerate(self.alerts):
            if alert.type == "velocity_quarantine" and alert.user_id == turn.sender_id:
                self.alerts[index:index + 1] = [velocity] if velocity is not None else []
                break
        else:
            if velocity is not None:
                self.alerts.append(velocity)

    def _update_network(self, previous, turn):
        user, target = turn.sender_id, previous.sender_id
        self.replies[user, target].append((previous, turn))
        forward = self.replies[user, target]
        reverse = self.replies.get((target, user), [])
        pairs = forward + reverse
        lsm = sum(language_style_matching(p.text, r.text) for p, r in pairs) / len(pairs)
        self.network.add_edge(user, target, depth=len(pairs), lsm=lsm,
                              reciprocity=2 * min(len(forward), len(reverse)) / len(pairs),
                              convergence=max(0.0, -slope([
                                  reply_style_distance(p.text, r.text)
                                  for p, r in forward
                              ]), -slope([
                                  reply_style_distance(p.text, r.text)
                                  for p, r in reverse
                              ])))

        self._network_version += 1
        self.alerts = detect_mirroring(self.replies) + [
            alert for alert in self.alerts if alert.type == "velocity_quarantine"
        ]

    def alert_types(self, user_id: str) -> set[str]:
        return {alert.type for alert in self.alerts if alert.user_id == user_id}

    def flagged(self, user_id):
        return bool(self.alert_types(user_id))

    def mirroring_warning(self, user_id):
        return next(alert.detail for alert in self.alerts
                    if alert.user_id == user_id and alert.type == "asymmetric_mirroring")

    def structural_embeddings(self):
        if self._embedding_version != self._network_version:
            self._embeddings = structural_embeddings(self.network)
            self._embedding_version = self._network_version
        return self._embeddings

    def symmetry(self, session_id):
        return conversation_symmetry(self.sessions.get(session_id, []))

    def compatibility(self, user, candidate):
        edge = self.network.get_edge_data(user, candidate, default={})
        shared = set(self.network[user]) & set(self.network[candidate])
        return (0.4 * edge.get("reciprocity", 0) + 0.3 * edge.get("lsm", 0)
                + 0.2 * min(edge.get("depth", 0) / 8, 1)
                + 0.1 * min(len(shared) / 2, 1))

    def cytoscape(self, session_id, view="conversation"):
        if view == "network":
            nodes = [dict(id=user, label=data["name"], color=data["color"].hex,
                          css=data["color"].css, flagged=self.flagged(user))
                     for user, data in self.network.nodes(data=True)]
            graph = self.network
        else:
            turns = self.sessions.get(session_id, [])
            nodes = [dict(id=t.turn_id, label=t.text, color=t.color.hex, css=t.color.css,
                          sender_id=t.sender_id, intent_label=t.intent_label)
                     for t in turns]
            graph = self.conversation.subgraph(t.turn_id for t in turns)

        edges = []
        for source, target, data in graph.edges(data=True):
            values = data["metrics"].model_dump() if view == "conversation" else data
            edges.append(dict(id=f"{source}:{target}", source=source, target=target,
                              width=edge_weight(values["lsm"]), **values))
        return {"nodes": [{"data": node} for node in nodes],
                "edges": [{"data": edge} for edge in edges]}
