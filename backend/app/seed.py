from datetime import UTC, datetime, timedelta

from app.schemas import ChatMessage

SEED_URGENCY = 0.35

PERSONAS = {
    "u_ada": ("Ada", "Curious and warm.", "curiosity"),
    "u_ben": ("Ben", "Analytical and quick to deflect.", "deflection"),
    "u_cleo": ("Cleo", "Open about feelings and attentive to others.", "vulnerability"),
    "u_dev": ("Dev", "Direct and decisive.", "dominance"),
    "u_mira": ("Mira", "Quick to adopt a partner’s style.", "mirroring"),
}
LINES = {
    "u_ada": ("I wonder what you noticed", "I wonder how you felt", "I wonder what you remember"),
    "u_ben": ("Technically the plan depends", "Anyway the estimate depends", "Technically the result depends"),
    "u_cleo": ("I am worried but I care", "I am scared but I care", "I am hurt but I care"),
    "u_dev": ("Decide now on timing", "Decide now on location", "Decide now on budget"),
}
MIRROR_SESSIONS = (
    ("u_ada", "I wonder how you felt",
     ("Exactly the plan", "Exactly the plan for you", "Exactly I heard you about timing",
      "Exactly I hear you")),
    ("u_dev", "Decide now on timing",
     ("Exactly the plan", "Exactly the plan for Tuesday", "Exactly the plan for Tuesday at noon",
      "Exactly on timing")),
)


def seed(graphs, maybe):
    for user, (name, bio, intent) in PERSONAS.items():
        graphs.ensure_user(user, name, bio, intent, urgency=SEED_URGENCY)

    timestamp = datetime.now(UTC) - timedelta(hours=1)

    def add(session, user, text):
        nonlocal timestamp
        maybe.invoke({"message": ChatMessage(session_id=session, sender_id=user,
                                           text=text, timestamp=timestamp)})
        timestamp += timedelta(seconds=12)

    for first, second in (("u_ada", "u_ben"), ("u_ben", "u_cleo"),
                          ("u_cleo", "u_dev"), ("u_dev", "u_ada")):
        for a, b in zip(LINES[first], LINES[second]):
            add(f"{first}-{second}", first, a)
            add(f"{first}-{second}", second, b)

    for partner, message, replies in MIRROR_SESSIONS:
        for reply, punctuation in zip(replies, (".", "!!", "!", "!!!")):
            add(f"{partner}-u_mira", partner, message + punctuation)
            add(f"{partner}-u_mira", "u_mira", reply + punctuation)
