"""Deterministic feature-level conversations with scenario-defined labels."""

from datetime import UTC, datetime, timedelta

import numpy as np

from app.services.graphify import TurnFeatures

MIRRORING = {
    "mirror_manipulator": True,
    "organic_convergence": False,
    "chameleon_register": False,
    "stable_consistent": False,
    "noisy_short": False,
    "high_chroma_volatile": False,
}
VELOCITY = {
    "spammer": True,
    "popular_calm": False,
    "one_intense_partner": False,
    "slow_churn": False,
}
START = datetime(2026, 1, 1, tzinfo=UTC)
CATEGORY_COUNT = 7
TARGET = "target"


def sample_style(rng, mix, noise):
    rates = np.maximum(0, mix + rng.normal(0, noise, CATEGORY_COUNT))
    return rates * (rng.uniform(0.25, 0.65) / (rates.sum() or 1))


def conversation(family, seed, difficulty):
    """Yield alternating partner turns and target replies, in chronological order."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0.005, 0.035) * (0.5 + 3 * difficulty)
    baseline = rng.dirichlet(np.full(CATEGORY_COUNT, 0.6))
    baseline_chroma = rng.uniform(0.08, 0.24)
    if family in VELOCITY:
        n_turns = int(rng.integers(6, 22))
        n_partners = 1 if family == "one_intense_partner" else int(rng.integers(5, 12))
        spacing = rng.uniform(10, 55)
        if family == "slow_churn":
            spacing = rng.uniform(2, 5) * 86400
        strength = rng.uniform(0.06, 0.17) if family == "popular_calm" else rng.uniform(0.18, 0.32)
        partner_styles = rng.dirichlet(np.ones(CATEGORY_COUNT), n_partners)
        partner_chroma = rng.uniform(0.06, 0.26, n_partners)
        elapsed = 0.0
        for index in range(n_turns):
            partner = index % n_partners
            elapsed += spacing * rng.uniform(0.5, 1.5)
            yield from exchange(rng, partner, elapsed, partner_styles[partner], baseline,
                                partner_chroma[partner], strength, noise)
        return

    if family not in MIRRORING:
        raise ValueError(f"unknown scenario {family}")
    n_partners = int(rng.integers(2, 5))
    n_rounds = int(rng.integers(4, 11)) if family != "noisy_short" else int(rng.integers(1, 4))
    strength = rng.uniform(0.65, 1.0) if family == "mirror_manipulator" else rng.uniform(0.08, 0.32)
    partner_styles = rng.dirichlet(np.full(CATEGORY_COUNT, 0.22), n_partners)
    registers = rng.dirichlet(np.full(CATEGORY_COUNT, 0.28), n_partners)
    partner_chromas = rng.uniform(0.07, 0.24, n_partners)
    midpoint = (baseline + partner_styles.mean(axis=0)) / 2
    for index in range(n_rounds):
        progress = index / max(1, n_rounds - 1)
        for partner, initial_style in enumerate(partner_styles):
            partner_style, reply_style = initial_style, baseline
            before = np.clip(partner_chromas[partner] + rng.normal(0, 0.06), 0.02, 0.32)
            after = baseline_chroma
            if family == "mirror_manipulator":
                adoption = strength * (1 - np.exp(-rng.uniform(0.6, 1.4) * index))
                reply_style = (1 - adoption) * baseline + adoption * partner_style
                after = (1 - strength) * baseline_chroma + strength * before
            elif family == "organic_convergence":
                adoption = strength * progress
                partner_style = (1 - adoption) * initial_style + adoption * midpoint
                reply_style = (1 - adoption) * baseline + adoption * midpoint
                after = (1 - adoption) * baseline_chroma + adoption * before
            elif family == "chameleon_register":
                reply_style = (1 - strength) * registers[partner] + strength * baseline
            elif family == "high_chroma_volatile":
                after = rng.uniform(0.16, 0.32)
            elapsed = 600 * (index * n_partners + partner) + 10
            yield from exchange(rng, partner, elapsed, partner_style, reply_style, before, after, noise)


def exchange(rng, index, elapsed, before_style, after_style, before_chroma, after_chroma, noise):
    partner = f"partner_{index}"
    timestamp = START + timedelta(seconds=elapsed)
    before = float(np.clip(before_chroma + rng.normal(0, noise / 3), 0.02, 0.32))
    after = float(np.clip(after_chroma + rng.normal(0, noise / 3), 0.02, 0.32))
    yield TurnFeatures(partner, TARGET, timestamp - timedelta(seconds=1),
                  sample_style(rng, before_style, noise), before)
    yield TurnFeatures(TARGET, partner, timestamp, sample_style(rng, after_style, noise), after)
