"""``POST /v1/estimate/from-transcript`` — transcript → grounded estimate."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, HTTPException, status

from app.generation.rag.errors import RagError
from app.generation.rag.estimator import estimate_from_transcript
from app.generation.rag.schemas import ErrorResponse, Estimate, EstimateRequest
from app.logging_config import get_tracer_logger

router = APIRouter(prefix="/v1/estimate", tags=["rag-estimate"])
_trace = get_tracer_logger()


@router.post(
    "/from-transcript",
    response_model=Estimate,
    status_code=status.HTTP_200_OK,
    summary="Grounded estimate from transcript",
    description=(
        "Runs the Session 09 RAG loop: reformulate → embed → filtered "
        "retrieve (optional cross-encoder rerank) → assemble → generate a "
        "citation-backed engineer-day estimate. Soft-fail retrieval returns "
        "``confidence='insufficient'``. Pass ``idempotency_key`` to reuse a "
        "prior result without re-running the LLM pipeline."
    ),
    response_description="Citation-backed grounded estimate.",
    responses={
        status.HTTP_200_OK: {
            "description": "Estimate produced (may be insufficient-context).",
            "model": Estimate,
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Request body failed Pydantic validation.",
            "model": ErrorResponse,
        },
        status.HTTP_502_BAD_GATEWAY: {
            "description": "Pipeline stage failed (reformulation / retrieval / generation).",
            "model": ErrorResponse,
        },
    },
)
async def from_transcript(body: EstimateRequest) -> Estimate:
    """Produce a grounded estimate from a raw transcript.

    :arg body: Transcript payload with optional idempotency / rerank flags.
    :return: Grounded ``Estimate``.
    :raises HTTPException: 502 when a pipeline ``RagError`` is raised.
    """
    request_id = str(uuid4())
    _trace.info(
        "rag.estimate.received",
        request_id=request_id,
        endpoint="POST /v1/estimate/from-transcript",
        transcript=body.transcript,
        idempotency_key=body.idempotency_key,
        rerank=body.rerank,
    )
    try:
        estimate = await estimate_from_transcript(
            body.transcript,
            idempotency_key=body.idempotency_key,
            search_mode=body.search_mode,
            rerank=body.rerank,
        )
    except RagError as exc:
        _trace.error(
            "rag.estimate.failed",
            request_id=request_id,
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to produce an estimate.",
        ) from exc

    _trace.info(
        "rag.estimate.completed",
        request_id=request_id,
        confidence=estimate.confidence,
        total_engineer_days=estimate.total_engineer_days,
        module_count=len(estimate.modules),
    )
    return estimate
