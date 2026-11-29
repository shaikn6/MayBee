import itertools
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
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
MAX_CONVERGENCE_SLOPE = 0.15
MIN_CHROMA_CORRELATION = 0.90
MIN_PARTNER_VARIATION = 0.30

MIN_REPLIES = 4
MIRRORING_MIN_PARTNERS = 2
LEGACY_MIRRORING_THRESHOLD = 0.5
LEGACY_VELOCITY_THRESHOLD = 0.20 / MAX_CHROMA

# Maximize calibration recall under the per-family 5% false-positive cap.
# See backend/ml/reports/detectors.md for the held-out results.
MIRRORING_THRESHOLD = 0.19369948309379842
VELOCITY_THRESHOLD = 0.5200257824746998

VELOCITY_WINDOW_TURNS = 8
VELOCITY_WINDOW_SECONDS = 300
VELOCITY_MIN_PARTNERS = 4


def placeholder_user(user_id):
    return dict(name=user_id, bio="", color=make_color("curiosity", 0, COLD_START_AUTHENTICITY))


@dataclass(frozen=True, eq=False)
class TurnFeatures:
    sender_id: str
    partner_id: str | None
    timestamp: datetime
    style: np.ndarray
    chroma: float


@dataclass(frozen=True)
class DetectorScore:
    score: float
    n_replies: int
    n_partners: int

    @property
    def evidence(self):
        return f"{self.n_replies} replies, {self.n_partners} distinct partners"

    def meets(self, threshold, min_replies, min_partners):
        return (self.score >= threshold and self.n_replies >= min_replies
                and self.n_partners >= min_partners)


def turn_features(turn, partner_id, style=None):
    if style is None:
        style = style_vector(turn.text)
    return TurnFeatures(turn.sender_id, partner_id, turn.timestamp, style, turn.color.c)


@lru_cache
def style_vector(text):
    words = WORDS.findall(text.lower())
    values = np.array([sum(w in category for w in words) for category in FUNCTION_WORDS],
                      dtype=float) / max(1, len(words))
    values.setflags(write=False)
    return values


def language_style_matching(a, b):
    first, second = style_vector(a), style_vector(b)
    return style_matching(first, second)


def style_matching(first, second):
    observed = (first + second) > 0
    if not observed.any():
        return 1.0
    scores = 1 - abs(first[observed] - second[observed]) / (first + second)[observed]
    return float(scores.mean())


def conversation_symmetry(turns, features=None):
    trajectories = defaultdict(list)
    for turn in turns:
        style = style_vector(turn.text) if features is None else features[turn.turn_id].style
        trajectories[turn.sender_id].append((turn.text, style))
    if len(trajectories) != 2:
        return 0.0
    first, second = trajectories.values()
    # Distinct texts with no function words provide no evidence of matching style.
    return sum(style_matching(a, b) for (text_a, a), (text_b, b) in zip(first, second)
               if text_a == text_b or (a + b).any()) / max(len(first), len(second))


@lru_cache
def style_mix(text):
    mix = normalized_style(style_vector(text))
    mix.setflags(write=False)
    return mix


def normalized_style(values):
    return values / (values.sum() or 1)


def style_distance(first, second):
    return float(abs(first - second).sum() / 2)


def feature_style_distance(previous, reply):
    return style_distance(normalized_style(previous.style), normalized_style(reply.style))


def edge_weight(lsm):
    return 1 + 5 * lsm


def slope(values):
    return float(np.polyfit(np.arange(len(values)), values, 1)[0]) if len(values) > 1 else 0.0


def detect_mirroring(turns, predecessors):
    """Score each directed pair from aligned reply and predecessor features in session order."""
    by_pair = defaultdict(list)
    for reply, previous in zip(turns, predecessors, strict=True):
        by_pair[reply.sender_id, reply.partner_id].append((previous, reply))

    centers = defaultdict(list)
    styles = {}
    for (user, partner), pairs in by_pair.items():
        previous, replies = zip(*pairs)
        reply_styles = [normalized_style(t.style) for t in replies]
        styles[user, partner] = reply_styles
        centers[user].append(np.mean(reply_styles, axis=0))
    variation = {}
    for user, values in centers.items():
        values = np.array(values)
        # With two partners, mean L1 deviation equals their total variation distance.
        variation[user] = float(np.abs(values - values.mean(axis=0)).sum(axis=1).mean())

    scores = {}
    for (user, partner), pairs in by_pair.items():
        previous, replies = zip(*pairs)
        partner_styles = [normalized_style(t.style) for t in previous]
        reply_styles = styles[user, partner]
        convergence = -slope([style_distance(p, r) for p, r in zip(partner_styles, reply_styles)])
        partner_drift = sum(style_distance(a, b) for a, b in itertools.pairwise(partner_styles))
        reply_drift = sum(style_distance(a, b) for a, b in itertools.pairwise(reply_styles))
        before, after = [t.chroma for t in previous], [t.chroma for t in replies]
        correlation = float(np.corrcoef(before, after)[0, 1]) if np.ptp(before) and np.ptp(after) else 0.0
        # The weakest signal controls the score. The original cutoffs all map to 0.5.
        signals = (max(0.0, convergence) / MAX_CONVERGENCE_SLOPE,
                   max(0.0, correlation) / MIN_CHROMA_CORRELATION,
                   variation[user] / MIN_PARTNER_VARIATION)
        weakest = min(signals) if reply_drift > partner_drift else 0.0
        scores[user, partner] = DetectorScore(weakest / (1 + weakest), len(pairs), len(centers[user]))
    return scores


def mirroring_alerts(scores):
    return [
        Alert(user_id=user, target_id=partner, severity=result.score, evidence=result.evidence,
              detail="Style converges toward this partner, chroma tracks theirs, and style varies across partners.")
        for (user, partner), result in scores.items()
        if result.meets(MIRRORING_THRESHOLD, MIN_REPLIES, MIRRORING_MIN_PARTNERS)
    ]


def velocity_window(turns):
    recent = sorted(turns, key=lambda turn: turn.timestamp)[-VELOCITY_WINDOW_TURNS:]
    return [turn for turn in recent
            if (recent[-1].timestamp - turn.timestamp).total_seconds() <= VELOCITY_WINDOW_SECONDS]


def detect_velocity(turns):
    """Score the most recent window in one sender’s feature history."""
    window = velocity_window(turns)
    partners = {t.partner_id for t in window if t.partner_id is not None}
    chroma = sum(t.chroma for t in window) / max(1, len(window))
    return DetectorScore(float(np.clip(chroma / MAX_CHROMA, 0, 1)),
                         sum(t.partner_id is not None for t in window), len(partners))


class GraphRepository:
    def __init__(self):
        self.conversation = nx.DiGraph()
        self.network = nx.Graph()
        self.sessions = defaultdict(list)
        self.histories = defaultdict(list)
        self.replies = defaultdict(list)
        self.features = {}
        self.feature_histories = defaultdict(list)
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
            if name is None and not bio and intent == "curiosity" and urgency == 0:
                self.add_user(user_id, **placeholder_user(user_id))
            else:
                self.add_user(user_id, user_id if name is None else name, bio,
                              make_color(intent, urgency, COLD_START_AUTHENTICITY))

    def intent_profile(self, user_id: str) -> dict[str, float]:
        history = self.histories.get(user_id, [])
        count = max(1, len(history))
        return {intent: sum(turn.intent_scores[intent] for turn in history) / count
                for intent in HUES}

    def authenticity(self, sender, message):
        history = self.feature_histories.get(sender)
        if not history:
            return COLD_START_AUTHENTICITY
        baseline = np.mean([normalized_style(turn.style) for turn in history], axis=0)
        return 1 - style_distance(baseline, style_mix(message))

    def add_turn(self, turn, style=None, *, replay=False):
        session = self.sessions[turn.session_id]
        previous = session[-1] if session else None
        partner = previous.sender_id if previous and previous.sender_id != turn.sender_id else None
        features = self.features[turn.turn_id] = turn_features(turn, partner, style)
        self.feature_histories[turn.sender_id].append(features)
        self.conversation.add_node(turn.turn_id, turn=turn)
        if previous:
            lsm = style_matching(self.features[previous.turn_id].style, features.style)
            similarity = np.dot(embedding(previous.text), embedding(turn.text))
            metrics = GraphEdgeMetrics(
                latency_s=(turn.timestamp - previous.timestamp).total_seconds(),
                semantic_shift=float(np.clip((1 - similarity) / 2, 0, 1)),
                lsm=lsm, weight=edge_weight(lsm),
            )
            self.conversation.add_edge(previous.turn_id, turn.turn_id, metrics=metrics)
            if previous.sender_id != turn.sender_id:
                self.replies[turn.sender_id, previous.sender_id].append((previous, turn))
                if not replay:
                    self._update_network(turn.sender_id, previous.sender_id)
                    self._refresh_mirroring_alerts()
        session.append(turn)
        self.histories[turn.sender_id].append(turn)
        if replay:
            return
        velocity = self._velocity_alert(turn.sender_id)
        for index, alert in enumerate(self.alerts):
            if alert.type == "velocity_quarantine" and alert.user_id == turn.sender_id:
                self.alerts[index:index + 1] = [velocity] if velocity is not None else []
                break
        else:
            if velocity is not None:
                self.alerts.append(velocity)

    def _velocity_alert(self, user, turn_order=None):
        turns = self.feature_histories[user]
        result = detect_velocity(turns)
        if not result.meets(VELOCITY_THRESHOLD, VELOCITY_MIN_PARTNERS, VELOCITY_MIN_PARTNERS):
            return None
        partners = {t.partner_id for t in velocity_window(turns) if t.partner_id is not None}
        def depth(partner):
            if turn_order is None:
                return self.network[user][partner]["depth"]
            # Live ingestion evaluates velocity at this user's last turn.
            last = turn_order[self.histories[user][-1].turn_id]
            return sum(turn_order[reply.turn_id] <= last
                       for pair in ((user, partner), (partner, user))
                       for _, reply in self.replies.get(pair, ()))

        strongest = min(partners, key=lambda partner: (-depth(partner), partner))
        return Alert(type="velocity_quarantine", user_id=user, target_id=strongest,
                     severity=result.score, evidence=result.evidence,
                     detail=f"High mean chroma ({result.score * MAX_CHROMA:.2f}) across recent partners.")

    def finish_replay(self):
        turn_order = {turn_id: index for index, turn_id in enumerate(self.conversation)}
        seen = set()
        for user, target in self.replies:
            if (target, user) in seen:
                continue
            seen.add((user, target))
            forward = self.replies[user, target]
            reverse = self.replies.get((target, user))
            # Match the accumulation order used by the last live update.
            if reverse and turn_order[reverse[-1][1].turn_id] > turn_order[forward[-1][1].turn_id]:
                self._update_network(target, user)
            else:
                self._update_network(user, target)

    def _update_network(self, user, target):
        forward = self.replies[user, target]
        reverse = self.replies.get((target, user), [])
        pairs = forward + reverse
        lsm = sum(style_matching(self.features[p.turn_id].style, self.features[r.turn_id].style)
                  for p, r in pairs) / len(pairs)
        self.network.add_edge(user, target, depth=len(pairs), lsm=lsm,
                              reciprocity=2 * min(len(forward), len(reverse)) / len(pairs),
                              convergence=max(0.0, -slope([
                                  feature_style_distance(self.features[p.turn_id], self.features[r.turn_id])
                                  for p, r in forward
                              ]), -slope([
                                  feature_style_distance(self.features[p.turn_id], self.features[r.turn_id])
                                  for p, r in reverse
                              ])))

        self._network_version += 1

    def refresh_alerts(self):
        self.alerts = []
        self._refresh_mirroring_alerts()
        turn_order = {turn_id: index for index, turn_id in enumerate(self.conversation)}
        self.alerts.extend(alert for user in self.histories
                           if (alert := self._velocity_alert(user, turn_order)) is not None)

    def _refresh_mirroring_alerts(self):
        feature_pairs = [(self.features[p.turn_id], self.features[r.turn_id])
                         for pairs in self.replies.values() for p, r in pairs]
        self.alerts = mirroring_alerts(detect_mirroring(
            [r for _, r in feature_pairs], [p for p, _ in feature_pairs]
        )) + [
            alert for alert in self.alerts if alert.type == "velocity_quarantine"
        ]

    def alert_types(self, user_id: str) -> set[str]:
        return {alert.type for alert in self.alerts if alert.user_id == user_id}

    def flagged(self, user_id):
        return bool(self.alert_types(user_id))

    def structural_embeddings(self):
        if self._embedding_version != self._network_version:
            self._embeddings = structural_embeddings(self.network)
            self._embedding_version = self._network_version
        return self._embeddings

    def symmetry(self, session_id):
        return conversation_symmetry(self.sessions.get(session_id, []), self.features)

    def compatibility(self, user, candidate):
        edge = self.network.get_edge_data(user, candidate, default={})
        shared = set(self.network[user]) & set(self.network[candidate])
        return (0.4 * edge.get("reciprocity", 0) + 0.3 * edge.get("lsm", 0)
                + 0.2 * min(edge.get("depth", 0) / 8, 1)
                + 0.1 * min(len(shared) / 2, 1))

    def cytoscape(self, session_id, view="conversation", visible_users: set[str] | None = None):
        if view == "network":
            graph = self.network if visible_users is None else self.network.subgraph(visible_users)
            nodes = []
            for user, data in graph.nodes(data=True):
                node = dict(id=user, label=data["name"], color=data["color"].hex, css=data["color"].css)
                if visible_users is None:
                    node["flagged"] = self.flagged(user)
                nodes.append(node)
            if visible_users is not None:
                for user in sorted(visible_users - graph.nodes):
                    profile = placeholder_user(user)
                    color = profile["color"]
                    nodes.append(dict(id=user, label=profile["name"], color=color.hex, css=color.css))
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
