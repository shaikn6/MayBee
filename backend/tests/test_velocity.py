from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.mark.parametrize(("spacing", "partner_count", "message", "flagged"), [
    (10, 4, "Urgent! Decide now!!!", True),
    (600, 4, "Urgent! Decide now!!!", False),
    (600, 1, "Urgent! Decide now!!!", False),
    (10, 4, "The meeting starts soon.", False),
])
def test_velocity_and_match_visibility(spacing, partner_count, message, flagged):
    start = datetime(2026, 11, 29, tzinfo=UTC)
    with TestClient(create_app()) as client:
        for index in range(4):
            partner = f"partner_{index % partner_count}"
            timestamp = start + timedelta(seconds=spacing * index)
            for sender, line in ((partner, "The meeting starts soon."), ("cycler", message)):
                response = client.post("/api/chat/analyze", json=dict(
                    session_id=partner, sender_id=sender, text=line, timestamp=timestamp.isoformat(),
                ))
                assert response.status_code == 200
        graph = client.get("/api/graph/global?view=network").json()
        velocity = [alert for alert in graph["alerts"] if alert["type"] == "velocity_quarantine"]
        assert [alert["user_id"] for alert in velocity] == (["cycler"] if flagged else [])
        node = next(node["data"] for node in graph["elements"]["nodes"] if node["data"]["id"] == "cycler")
        assert node["flagged"] is flagged

        cleo = client.get("/api/matches/u_cleo").json()
        ada = client.get("/api/matches/u_ada").json()
        assert "cycler" in {match["user_id"] for match in ada["matches"]}
        exclusions = {entry["user_id"]: entry["reason"] for entry in cleo["excluded"]}
        assert exclusions["u_mira"] == "Flagged for asymmetric mirroring"
        if flagged:
            assert exclusions["cycler"] == "Velocity quarantine (protecting high-vulnerability profile)"
            assert "cycler" not in {match["user_id"] for match in cleo["matches"]}
        else:
            assert "cycler" in {match["user_id"] for match in cleo["matches"]}
