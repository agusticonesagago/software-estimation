"""Integration test for Path B markdown attachment enrichment."""

from __future__ import annotations

from io import BytesIO
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.domain.schemas.llm import LLMResult


@pytest.fixture(autouse=True)
def _force_path_b(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure Path B is active for this module.

    :arg monkeypatch: Pytest monkeypatch fixture.
    :return: None.
    :raises: Does not raise under normal operation.
    """
    monkeypatch.setenv("ATTACHMENT_PATH", "b")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_session_estimate_path_b_enriches_markdown(client: TestClient) -> None:
    """Concatenate extracted markdown into the conversational transcript.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If enrichment does not reach the service.
    """
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    fake = LLMResult(
        estimation="## Estimation: Path B",
        provider="openai",
        model="gpt-4o-mini",
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1.0,
        cost_usd=0.0,
    )
    with patch(
        "app.foundation.llm.service.LLMService.generate_from_messages",
        return_value=fake,
    ) as mocked:
        response = client.post(
            f"/api/v1/sessions/{session_id}/estimate",
            data={
                "transcript": (
                    "Build a B2B SaaS dashboard for inventory alerts "
                    "with Slack notifications."
                )
            },
            files={
                "attachments": (
                    "brief.md",
                    BytesIO(b"Need SSO and CSV export for warehouse managers."),
                    "text/markdown",
                )
            },
        )
    assert response.status_code == 200
    transcript_arg = mocked.call_args.args[0]
    # messages list: ensure enriched content reached the LLM payload somehow
    joined = " ".join(
        str(item.get("content", "")) for item in transcript_arg if isinstance(item, dict)
    )
    assert "SSO" in joined or "CSV export" in joined
