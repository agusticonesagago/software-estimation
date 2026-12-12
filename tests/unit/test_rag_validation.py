"""Unit tests for citation and coherence guards."""

from __future__ import annotations

from app.generation.rag.schemas import (
    Estimate,
    RetrievedChunk,
    SourceCitation,
    TaskItem,
    WorkModule,
)
from app.generation.rag.validation import check_coherence, validate_citations


def _chunk(chunk_id: int) -> RetrievedChunk:
    """Build a minimal retrieved chunk.

    :arg chunk_id: Chunk primary key.
    :return: ``RetrievedChunk``.
    :raises: Does not raise under normal operation.
    """
    return RetrievedChunk(
        id=chunk_id,
        content="x",
        sector="finance",
        project_year=2024,
        chunk_type="budget_component",
        distance=0.1,
    )


def test_validate_citations_detects_fabricated_ids() -> None:
    """Fabricated source ids should be returned sorted.

    :return: None.
    :raises AssertionError: If fabricated list is wrong.
    """
    estimate = Estimate(
        confidence="medium",
        reasoning="ok",
        sources=[SourceCitation(source_id=1, relevance="primary", used_for="auth")],
        modules=[
            WorkModule(
                name="Auth",
                tasks=[TaskItem(name="JWT", engineer_days=3, sources=[1, 99])],
            )
        ],
    )
    assert validate_citations(estimate, [_chunk(1)]) == [99]


def test_check_coherence_insufficient() -> None:
    """Insufficient estimates must have empty numbers and an explanation.

    :return: None.
    :raises AssertionError: If coherence result is wrong.
    """
    bad = Estimate(
        confidence="insufficient",
        reasoning="n/a",
        total_engineer_days=10,
        insufficient_context_explanation="missing",
    )
    assert check_coherence(bad) is False
    good = Estimate(
        confidence="insufficient",
        reasoning="n/a",
        insufficient_context_explanation="No relevant budgets.",
    )
    assert check_coherence(good) is True
