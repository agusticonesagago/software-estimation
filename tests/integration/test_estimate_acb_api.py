"""Integration test for the ACB session estimate endpoint."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.domain.schemas.critic import CriticFeedback
from app.domain.schemas.llm import LLMResult


def test_estimate_acb_returns_trace(client: TestClient) -> None:
    """Return estimation text plus an ``acb`` audit payload.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If response shape is wrong.
    """
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    fake = LLMResult(
        estimation="## Estimation: ACB Demo",
        provider="openai",
        model="gpt-4o-mini",
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1.0,
        cost_usd=0.0,
    )
    with (
        patch(
            "app.foundation.llm.service.LLMService.generate_from_messages",
            return_value=fake,
        ),
        patch(
            "app.generation.cag.estimation.Critic.review",
            return_value=CriticFeedback(
                verdict="accept",
                issues=[],
                confidence_in_review=90,
            ),
        ),
    ):
        response = client.post(
            f"/api/v1/sessions/{session_id}/estimate-acb",
            data={
                "transcript": (
                    "Build a B2B SaaS dashboard for inventory alerts "
                    "with Slack notifications."
                )
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["text"].startswith("## Estimation")
    assert body["acb"]["final_decision"] == "accept"
    assert body["acb"]["iterations_run"] >= 1
