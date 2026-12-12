"""Unit tests for context assembly and token truncation."""

from __future__ import annotations

from app.generation.rag.context_assembler import (
    build_context_block,
    truncate_to_token_budget,
)
from app.generation.rag.schemas import RetrievedChunk


class _FakeEncoder:
    """Count each character as one token for predictable truncation tests."""

    def encode(self, text: str) -> list[int]:
        """Encode ``text`` as one token per character.

        :arg text: Input string.
        :return: List of integer token ids.
        :raises: Does not raise under normal operation.
        """
        return list(range(len(text)))


def _chunk(chunk_id: int, content: str) -> RetrievedChunk:
    """Build a retrieved chunk for assembler tests.

    :arg chunk_id: Chunk id.
    :arg content: Chunk body.
    :return: ``RetrievedChunk``.
    :raises: Does not raise under normal operation.
    """
    return RetrievedChunk(
        id=chunk_id,
        content=content,
        sector="finance",
        project_year=2024,
        chunk_type="budget_component",
        distance=0.2,
    )


def test_build_context_block_wraps_sources() -> None:
    """Each chunk should become a ``<source>`` element with its id.

    :return: None.
    :raises AssertionError: If markup is missing.
    """
    block = build_context_block([_chunk(7, "hello")])
    assert 'id="7"' in block
    assert "hello" in block
    assert block.startswith("<source")


def test_truncate_to_token_budget_keeps_leading_chunks() -> None:
    """Overflow should drop trailing chunks without splitting.

    :return: None.
    :raises AssertionError: If truncation behaviour is wrong.
    """
    from app.generation.rag.context_assembler import _wrap_chunk

    first = _chunk(1, "aa")
    second = _chunk(2, "x" * 200)
    first_cost = len(_wrap_chunk(first))
    kept = truncate_to_token_budget(
        [first, second],
        max_context_tokens=first_cost + 10,
        encoder=_FakeEncoder(),
    )
    assert [c.id for c in kept] == [1]
