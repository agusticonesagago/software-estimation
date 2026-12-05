"""Unit tests for dynamic audience tier resolution."""

from __future__ import annotations

from app.generation.conversation.models import ProjectMetadata
from app.generation.conversation.tier_resolver import Tier, resolve_tier


def test_resolve_tier_nda_to_executive() -> None:
    """NDA language maps to executive tier.

    :return: None.
    :raises AssertionError: If tier/rule are wrong.
    """
    tier, rule = resolve_tier(
        transcript="Please keep this under NDA while we estimate.",
        metadata=ProjectMetadata(),
    )
    assert tier is Tier.EXECUTIVE
    assert rule == "nda_detected"


def test_resolve_tier_override_wins() -> None:
    """Explicit override beats transcript heuristics.

    :return: None.
    :raises AssertionError: If override is ignored.
    """
    tier, rule = resolve_tier(
        transcript="Please keep this under NDA while we estimate.",
        metadata=ProjectMetadata(),
        override=Tier.DEVELOPER,
    )
    assert tier is Tier.DEVELOPER
    assert rule == "explicit_override"


def test_resolve_tier_default() -> None:
    """Neutral transcript yields default tier.

    :return: None.
    :raises AssertionError: If default rule does not fire.
    """
    tier, rule = resolve_tier(
        transcript="Build a small dashboard for inventory alerts.",
        metadata=ProjectMetadata(),
    )
    assert tier is Tier.DEFAULT
    assert rule == "default"
