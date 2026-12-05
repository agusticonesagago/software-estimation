"""Schemas for Actor-Critic-Boss orchestration traces."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.domain.schemas.estimation import EstimationResponse
from app.domain.schemas.session import SessionEstimateResponse

BossDecision = Literal["accept", "iterate", "synthesize"]


class ACBIteration(BaseModel):
    """One Actor→Critic cycle recorded by the Boss."""

    iteration: int = Field(..., ge=0)
    decision_after: BossDecision
    critic_verdict: str
    critic_confidence: int = Field(ge=0, le=100)
    issue_summary: list[str] = Field(default_factory=list)


class BossTrace(BaseModel):
    """Audit trail for an ACB run."""

    final_decision: BossDecision = "accept"
    iterations_run: int = 0
    iterations: list[ACBIteration] = Field(default_factory=list)


class ACBResponse(SessionEstimateResponse):
    """Session estimate plus ACB audit fields."""

    acb: BossTrace = Field(..., description="Actor-Critic-Boss decision trace.")


class ACBOneShotResponse(EstimationResponse):
    """One-shot estimate plus ACB audit fields."""

    acb: BossTrace = Field(..., description="Actor-Critic-Boss decision trace.")
