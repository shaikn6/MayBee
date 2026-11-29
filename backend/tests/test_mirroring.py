import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.graphify import (
    MIN_REPLIES,
    detect_mirroring,
    mirroring_alerts,
    turn_features,
)


@pytest.fixture
def seeded(data_dir):
    with TestClient(create_app()) as client:
        yield client


def test_seeded_alerts_and_exclusions(seeded):
    users = seeded.get("/api/users").json()
    assert len(users) == 5
    assert {user["user_id"] for user in users if user["flagged"]} == {"u_mira"}
    assert {alert.target_id for alert in seeded.app.state.graphs.alerts} == {"u_ada", "u_dev"}
    for user in users:
        partners = {target for sender, target in seeded.app.state.graphs.replies
                    if sender == user["user_id"]}
        assert len(partners) >= 2
        if user["user_id"] != "u_mira":
            result = seeded.get(f"/api/matches/{user['user_id']}").json()
            assert {item["user_id"] for item in result["excluded"]} == {"u_mira"}
            assert all(item["user_id"] != "u_mira" for item in result["matches"])


def alerts_for(replies):
    predecessors, turns = [], []
    for pairs in replies.values():
        for previous, reply in pairs:
            predecessors.append(turn_features(previous, None))
            turns.append(turn_features(reply, previous.sender_id))
    return mirroring_alerts(detect_mirroring(turns, predecessors))


def test_no_alert_with_short_history(seeded):
    replies = seeded.app.state.graphs.replies
    assert alerts_for({key: pairs[:MIN_REPLIES - 1] for key, pairs in replies.items()}) == []


@pytest.mark.parametrize("condition", ["chroma", "convergence", "cross_partner_variation"])
def test_each_signal_is_required(seeded, condition):
    replies = {key: list(value) for key, value in seeded.app.state.graphs.replies.items()}
    for key, pairs in list(replies.items()):
        if key[0] != "u_mira":
            continue
        if condition == "chroma":
            replies[key] = [(p, r.model_copy(update={"color": pairs[0][1].color})) for p, r in pairs]
        elif condition == "convergence":
            replies[key] = [(p, r.model_copy(update={"text": pairs[0][1].text})) for p, r in pairs]
        elif key[1] == "u_dev":
            del replies[key]
    assert alerts_for(replies) == []
