"""Post-generation checks for grounded estimates."""

from __future__ import annotations

from app.generation.rag.schemas import Estimate, RetrievedChunk


def validate_citations(
    estimate: Estimate,
    retrieved_chunks: list[RetrievedChunk],
) -> list[int]:
    """Return the cited source ids that were never retrieved (fabricated).

    :arg estimate: The generated estimate to inspect.
    :arg retrieved_chunks: Chunks the estimate was supposed to be grounded in.
    :return: Sorted, de-duplicated fabricated source ids (empty if all valid).
    :raises: Does not raise under normal operation.
    """
    valid_ids = {chunk.id for chunk in retrieved_chunks}

    cited_ids: set[int] = {citation.source_id for citation in estimate.sources}
    for module in estimate.modules:
        for task in module.tasks:
            cited_ids.update(task.sources)

    return sorted(cited_ids - valid_ids)


def check_coherence(estimate: Estimate) -> bool:
    """Return whether the estimate's confidence level matches its content.

    When ``confidence == "insufficient"``: both numeric totals must be ``None``,
    ``modules`` must be empty, and ``insufficient_context_explanation`` must be
    non-empty. Any other confidence level is considered coherent here.

    :arg estimate: Estimate to validate.
    :return: ``True`` when coherent.
    :raises: Does not raise under normal operation.
    """
    if estimate.confidence != "insufficient":
        return True
    return (
        estimate.total_engineer_days is None
        and estimate.duration_weeks is None
        and not estimate.modules
        and bool(estimate.insufficient_context_explanation)
    )
