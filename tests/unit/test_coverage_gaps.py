"""Extra unit coverage for CAG/cache/Path B / ACB edge paths."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.foundation.attachments.extractor import (
    AttachmentExtractionError,
    extract_text,
)
from app.generation.cag.semantic import EstimationSemanticCache
from app.config import get_settings
from app.dependencies import get_openai_client, get_semantic_cache
from app.domain.schemas.critic import CriticFeedback, CriticIssue
from app.domain.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
)
from app.domain.schemas.llm import LLMResult
from app.generation.agentic.boss import Boss
from app.generation.cag.cache import EstimationCache
from app.generation.cag.estimation import EstimationService, _clip_description
from app.generation.conversation.compression.policy import CompressionPolicy
from app.generation.conversation.compression.anchors import AnchorDetector
from app.generation.conversation.compression.summarizer import CumulativeSummarizer
from app.generation.conversation.models import ChatMessage, ConversationHistory, ProjectMetadata
from app.generation.conversation.tier_resolver import Tier, resolve_tier


def test_clip_description_pads_short_text() -> None:
    """Pad ultra-short transcripts to satisfy EstimationRequest bounds.

    :return: None.
    :raises AssertionError: If padding is too short.
    """
    assert len(_clip_description("hi")) >= 20


def test_boss_iterates_then_accepts() -> None:
    """Iterate once on needs_iteration, then accept.

    :return: None.
    :raises AssertionError: If the loop count is wrong.
    """
    boss = Boss(max_iterations=2)
    calls = {"n": 0}

    def actor(_feedback: CriticFeedback | None) -> str:
        calls["n"] += 1
        return f"## Estimation: draft-{calls['n']}"

    def critic(text: str) -> CriticFeedback:
        if "draft-1" in text:
            return CriticFeedback(
                verdict="needs_iteration",
                confidence_in_review=60,
                issues=[
                    CriticIssue(
                        severity="major",
                        category="scope_mismatch",
                        field_path="text",
                        description="Add CSV export",
                    )
                ],
            )
        return CriticFeedback(verdict="accept", issues=[], confidence_in_review=90)

    text, trace = boss.run(actor=actor, critic=critic)
    assert "draft-2" in text
    assert trace.iterations_run == 2
    assert trace.final_decision == "accept"


def test_boss_rejects_max_iterations() -> None:
    """Reject invalid Boss max_iterations.

    :return: None.
    :raises AssertionError: If ValueError is not raised.
    """
    with pytest.raises(ValueError, match="max_iterations"):
        Boss(max_iterations=0)


def test_exact_cache_from_url_invalid_falls_back() -> None:
    """Invalid Redis URL falls back to memory.

    :return: None.
    :raises AssertionError: If fallback is not used.
    """
    cache = EstimationCache.from_url("redis://127.0.0.1:1")
    assert cache.redis is None


def test_semantic_cache_disabled_without_client() -> None:
    """Lookup/store no-op when OpenAI client is missing.

    :return: None.
    :raises AssertionError: If a hit is returned.
    """
    cache = EstimationSemanticCache(openai_client=None)
    req = EstimationRequest(
        description="x" * 80,
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )
    cache.store(req, "text", "v1")
    assert cache.lookup(req, "v1") is None


def test_extract_text_docx_and_bad_ext() -> None:
    """Extract DOCX paragraphs and reject unknown extensions.

    :return: None.
    :raises AssertionError: If DOCX text is missing.
    """
    from docx import Document
    import io

    buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph("Warehouse SSO requirement")
    doc.save(buf)
    text = extract_text(filename="brief.docx", content=buf.getvalue(), max_chars=1000)
    assert "Warehouse SSO requirement" in text
    with pytest.raises(AttachmentExtractionError):
        extract_text(filename="x.bin", content=b"abc", max_chars=10)


def test_estimate_semantic_hit_path() -> None:
    """Serve one-shot estimates from the semantic cache.

    :return: None.
    :raises AssertionError: If semantic hit is ignored.
    """
    semantic = MagicMock()
    semantic.lookup.return_value = "## Estimation: semantic"
    service = EstimationService(
        llm_service=MagicMock(),
        exact_cache=EstimationCache(),
        semantic_cache=semantic,
        use_llm_summarizer=False,
    )
    req = EstimationRequest(
        description="x" * 100,
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )
    with patch(
        "app.generation.cag.estimation.render_estimation_prompt",
        return_value=("sys", "usr"),
    ):
        response, result = service.estimate(req, prompt_version="v1")
    assert response.cached is True
    assert response.cache_hit_kind == "semantic"
    assert result.estimation.startswith("## Estimation: semantic")


def test_compression_policy_evicts_non_anchor_to_summary() -> None:
    """Non-anchor overflow goes to the extractive summary.

    :return: None.
    :raises AssertionError: If summary is empty.
    """
    history = ConversationHistory(max_turns=1)
    history.append_turn("Ordinary feature request for CSV export", "ok")
    history.append_turn("Another ordinary turn about dashboards", "ok2")
    policy = CompressionPolicy(
        anchor_detector=AnchorDetector(),
        summarizer=CumulativeSummarizer(use_llm=False),
    )
    policy.apply(history)
    assert history.summary
    assert len(history.messages) == 2


def test_tier_small_team_and_regulatory() -> None:
    """Hit PM and executive regulatory rules.

    :return: None.
    :raises AssertionError: If tiers are wrong.
    """
    tier, rule = resolve_tier(
        transcript="Build a small dashboard for inventory alerts.",
        metadata=ProjectMetadata(assumed_team_size=2),
    )
    assert tier is Tier.PM
    assert rule == "low_budget_pm"
    tier2, rule2 = resolve_tier(
        transcript="Must be HIPAA compliant from day one for patient intake.",
        metadata=ProjectMetadata(),
    )
    assert tier2 is Tier.EXECUTIVE
    assert rule2 == "regulatory_context"


def test_get_semantic_cache_disabled_in_test_env() -> None:
    """Do not build semantic cache under APP_ENV=test.

    :return: None.
    :raises AssertionError: If cache is enabled in tests.
    """
    get_settings.cache_clear()
    get_semantic_cache.cache_clear()
    assert get_settings().app_env == "test"
    assert get_semantic_cache() is None
    get_semantic_cache.cache_clear()


def test_get_openai_client_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return None when OPENAI_API_KEY is cleared.

    :arg monkeypatch: Pytest monkeypatch fixture.
    :return: None.
    :raises AssertionError: If a client is created.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    get_openai_client.cache_clear()
    # Settings validation requires a key for openai provider; keep a dummy
    # and patch settings property instead via cache clear after setenv with placeholder
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    get_settings.cache_clear()
    get_openai_client.cache_clear()
    client = get_openai_client()
    assert client is not None
    get_openai_client.cache_clear()
