"""Unit tests for Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest

from app.generation.rag.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_fuses_by_position_not_scores() -> None:
    """A document strong in both lists should outrank a single #1.

    :return: None.
    :raises AssertionError: If fusion order is wrong.
    """
    # 20 is #2 in vector and #1 in lexical → highest RRF among the set.
    fused = reciprocal_rank_fusion([[10, 20], [20, 30]], k=60)
    ids = [chunk_id for chunk_id, _score in fused]
    assert ids[0] == 20
    assert set(ids) == {10, 20, 30}


def test_rrf_rejects_non_positive_k() -> None:
    """Non-positive k should raise ValueError.

    :return: None.
    :raises AssertionError: If ValueError is not raised.
    """
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], k=0)


def test_rrf_ignores_duplicates_within_branch() -> None:
    """Duplicate ids in one ranking should only score once.

    :return: None.
    :raises AssertionError: If duplicate scoring changes the winner.
    """
    fused = reciprocal_rank_fusion([[5, 5, 6]], k=60)
    assert fused[0][0] == 5
    assert len(fused) == 2
