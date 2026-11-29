from functools import lru_cache
from hashlib import blake2b

import numpy as np
from qdrant_client import QdrantClient, models

from app.services.chromatic_encoder import HUES, WORDS

DIMENSIONS = 64
COMPLEMENTS = dict(curiosity="vulnerability", empathy="mirroring",
                   vulnerability="empathy", deflection="curiosity",
                   dominance="empathy", mirroring="dominance")


@lru_cache
def embedding(text: str) -> tuple[float, ...]:
    values = np.zeros(DIMENSIONS)
    for word in WORDS.findall(text.lower()):
        digest = blake2b(word.encode(), digest_size=2).digest()
        values[digest[0] % DIMENSIONS] += 1 if digest[1] % 2 else -1
    norm = np.linalg.norm(values)
    return tuple((values / norm if norm else values).tolist())


class VectorRepository:
    def __init__(self):
        self.profile_ids = {}
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "profiles", vectors_config=models.VectorParams(size=len(HUES), distance=models.Distance.COSINE)
        )

    def save_profile(self, user_id, scores):
        point_id = self.profile_ids.setdefault(user_id, len(self.profile_ids))
        self.client.upsert("profiles", [
            models.PointStruct(id=point_id,
                               vector=[scores[key] for key in HUES],
                               payload={"user_id": user_id})
        ])

    def complementary(self, scores):
        if not self.profile_ids:
            return []
        query = [0.05] * len(HUES)
        for source, target in COMPLEMENTS.items():
            query[list(HUES).index(target)] += scores[source]
        return [(p.payload["user_id"], float(p.score)) for p in
                self.client.query_points("profiles", query=query,
                                         limit=len(self.profile_ids)).points]
