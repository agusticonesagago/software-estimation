"""Reciprocal Rank Fusion (RRF) — combine independent rankings by position.

RRF fuses rankings by POSITION, not by score. That is required when branches
produce incomparable scores: cosine distance (lower = better) vs ``ts_rank_cd``
(higher = better). Normalising those onto one scale is corpus-dependent; RRF
only trusts each branch's order.

Score of a document: ``sum(1 / (k + rank))`` over rankings it appears in
(0-based rank). ``k`` damps top positions (Cormack et al. default: 60).
"""

from __future__ import annotations

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[tuple[int, float]]:
    """Fuse several id rankings into one, best first.

    :arg rankings: One best→worst id list per branch (empty lists allowed).
    :arg k: Positive RRF smoothing constant.
    :return: ``(chunk_id, fused_score)`` pairs sorted by score descending.
    :raises ValueError: If ``k`` is not positive.
    """
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be positive")

    scores: dict[int, float] = {}
    for ranking in rankings:
        seen: set[int] = set()
        for position, chunk_id in enumerate(ranking):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + position)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
