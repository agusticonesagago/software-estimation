"""Schemas for the free-text Critic review."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CriticVerdict = Literal["accept", "needs_iteration", "reject"]
IssueSeverity = Literal["critical", "major", "minor"]


class CriticIssue(BaseModel):
    """One defect flagged by the Critic."""

    severity: IssueSeverity = Field(..., description="Defect severity.")
    category: str = Field(..., description="Short category tag.")
    field_path: str = Field(default="text", description="Field under review.")
    description: str = Field(..., description="What is wrong.")
    suggested_fix: str | None = Field(
        default=None,
        description="Optional one-line fix hint.",
    )


class CriticFeedback(BaseModel):
    """Structured critic output for the Boss loop."""

    verdict: CriticVerdict = Field(..., description="accept / needs_iteration / reject.")
    issues: list[CriticIssue] = Field(default_factory=list)
    confidence_in_review: int = Field(
        default=50,
        ge=0,
        le=100,
        description="Critic self-confidence 0..100.",
    )
