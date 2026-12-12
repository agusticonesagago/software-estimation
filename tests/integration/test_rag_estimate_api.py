"""Integration tests for ``POST /v1/estimate/from-transcript``."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.generation.rag.errors import GenerationError
from app.generation.rag.schemas import Estimate


def test_from_transcript_happy_path(client: TestClient) -> None:
    """Endpoint should return the orchestrator Estimate.

    :arg client: Shared FastAPI test client.
    :return: None.
    :raises AssertionError: If status or body is wrong.
    """
    fake = Estimate(
        confidence="medium",
        reasoning="grounded",
        total_engineer_days=40,
        duration_weeks=8,
    )
    with patch(
        "app.api.rag_estimate.estimate_from_transcript",
        new=AsyncMock(return_value=fake),
    ):
        response = client.post(
            "/v1/estimate/from-transcript",
            json={
                "transcript": "Client wants a B2B payments marketplace with Stripe "
                "Connect, KYC onboarding, and SAP sync for finance in DE. "
                "BaFin controls and a six month MVP are required for delivery."
            },
        )
    assert response.status_code == 200
    assert response.json()["total_engineer_days"] == 40


def test_from_transcript_pipeline_error(client: TestClient) -> None:
    """Pipeline RagError should map to HTTP 502.

    :arg client: Shared FastAPI test client.
    :return: None.
    :raises AssertionError: If status is not 502.
    """
    with patch(
        "app.api.rag_estimate.estimate_from_transcript",
        new=AsyncMock(side_effect=GenerationError("boom")),
    ):
        response = client.post(
            "/v1/estimate/from-transcript",
            json={
                "transcript": "Client wants a B2B payments marketplace with Stripe "
                "Connect, KYC onboarding, and SAP sync for finance in DE. "
                "BaFin controls and a six month MVP are required for delivery."
            },
        )
    assert response.status_code == 502
