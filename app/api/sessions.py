"""HTTP routes for conversational estimation sessions."""

from typing import Annotated
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)

from app.foundation.attachments import (
    AttachmentExtractionError,
    AttachmentValidationError,
    UnsupportedAttachmentError,
    UploadedAttachment,
    enrich_transcript,
    extract_text,
    upload_attachments,
)
from app.config import get_settings
from app.dependencies import get_estimation_service, get_session_store
from app.foundation.guardrails.input import InputGuardrailViolation
from app.foundation.guardrails.output import OutputGuardrailViolation
from app.logging_config import get_tracer_logger
from app.domain.schemas.acb import ACBResponse
from app.domain.schemas.estimation import (
    DEFAULT_PROMPT_VERSION,
    ErrorResponse,
    PromptVersion,
)
from app.domain.schemas.session import (
    CreateSessionResponse,
    SessionEstimateResponse,
    SessionSnapshotResponse,
    TurnObserved,
)
from app.generation.cag.estimation import EstimationService
from app.generation.conversation import Session, SessionStore

router = APIRouter(tags=["sessions"])
_trace = get_tracer_logger()

_MIN_TRANSCRIPT_LENGTH = 20
_MAX_TRANSCRIPT_LENGTH = 2000


def _messages_in_window(session: Session) -> int:
    """Count messages retained after compression (system + summary + anchors + turns).

    :arg session: Active session.
    :return: Message count including system when set.
    :raises: Does not raise under normal operation.
    """
    return len(session.history.to_messages_list())


@router.post(
    "/sessions",
    response_model=CreateSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an estimation session",
    description=(
        "Allocates an empty in-memory conversation (sliding history + "
        "``ProjectMetadata``) and returns a UUID ``session_id``. Pass that id "
        "on later multi-turn estimate calls to reuse memory within this "
        "process. Sessions are not persisted across API restarts."
    ),
    response_description="New session identifier.",
    responses={
        status.HTTP_201_CREATED: {
            "description": "Session created in process memory.",
            "model": CreateSessionResponse,
        },
    },
)
def create_session(
    store: Annotated[SessionStore, Depends(get_session_store)],
) -> CreateSessionResponse:
    """Create a new empty estimation session.

    :arg store: Injected in-process session store.
    :return: ``session_id`` for subsequent multi-turn calls.
    :raises: Does not raise under normal operation.
    """
    request_id = str(uuid4())
    settings = get_settings()
    session = store.create(max_turns=settings.session_max_turns)
    _trace.info(
        "session.created",
        request_id=request_id,
        endpoint="POST /api/v1/sessions",
        session_id=session.session_id,
        max_turns=settings.session_max_turns,
    )
    return CreateSessionResponse(session_id=session.session_id)


@router.get(
    "/sessions/{session_id}",
    response_model=SessionSnapshotResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect a session snapshot",
    description=(
        "Debug/stress endpoint: returns ``project_metadata``, sliding-window "
        "sizes, anchors/summary/tier after compression, and the last "
        "``turn_observed`` payload so runners can evaluate metrics without "
        "scraping logs."
    ),
    response_description="In-memory session snapshot.",
    responses={
        status.HTTP_200_OK: {
            "description": "Session found.",
            "model": SessionSnapshotResponse,
        },
        status.HTTP_404_NOT_FOUND: {
            "description": "Unknown ``session_id``.",
            "model": ErrorResponse,
        },
    },
)
def get_session(
    session_id: str,
    store: Annotated[SessionStore, Depends(get_session_store)],
) -> SessionSnapshotResponse:
    """Return a debug snapshot of an in-memory session.

    :arg session_id: UUID from ``POST /sessions``.
    :arg store: Injected in-process session store.
    :return: Metadata, window sizes, and last ``turn_observed``.
    :raises HTTPException: 404 when the session is unknown.
    """
    session = store.get(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown session_id: {session_id}",
        )
    last = None
    if session.last_turn_observed is not None:
        last = TurnObserved.model_validate(session.last_turn_observed)
    return SessionSnapshotResponse(
        session_id=session.session_id,
        message_count=_messages_in_window(session),
        turn_count=session.history.turn_count,
        anchors_count=len(session.history.anchors),
        summary_chars=len(session.history.summary or ""),
        last_resolved_tier=session.last_resolved_tier,
        last_tier_rule=session.last_tier_rule,
        summary=session.history.summary,
        anchors=[message.content for message in session.history.anchors],
        project_metadata=session.metadata,
        last_turn_observed=last,
    )


@router.post(
    "/sessions/{session_id}/estimate",
    response_model=SessionEstimateResponse,
    status_code=status.HTTP_200_OK,
    summary="Multi-turn estimate with optional attachments",
    description=(
        "Accepts ``multipart/form-data`` with ``transcript`` and optional "
        "``attachments`` (PDF / DOCX / text). Default **Path B**: local text "
        "extraction (``pypdf`` / ``python-docx``) concatenated into the "
        "transcript. Set ``ATTACHMENT_PATH=a`` for provider Files API. Emits "
        "``turn_observed`` from the estimation conductor."
    ),
    response_description="Free-text estimation plus prompt version.",
    responses={
        status.HTTP_200_OK: {
            "description": "Estimation generated for this session turn.",
            "model": SessionEstimateResponse,
        },
        status.HTTP_404_NOT_FOUND: {
            "description": "Unknown ``session_id``.",
            "model": ErrorResponse,
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid transcript length or attachment validation.",
            "model": ErrorResponse,
        },
        status.HTTP_502_BAD_GATEWAY: {
            "description": "Upstream LLM / Files API failure.",
            "model": ErrorResponse,
        },
    },
)
async def estimate_session(
    session_id: str,
    transcript: Annotated[
        str,
        Form(
            description="Meeting / project transcript for this turn.",
            min_length=_MIN_TRANSCRIPT_LENGTH,
            max_length=_MAX_TRANSCRIPT_LENGTH,
        ),
    ],
    store: Annotated[SessionStore, Depends(get_session_store)],
    estimation_service: Annotated[
        EstimationService,
        Depends(get_estimation_service),
    ],
    attachments: Annotated[
        list[UploadFile] | None,
        File(description="Optional complementary documents (Path B by default)."),
    ] = None,
    prompt_version: Annotated[
        PromptVersion,
        Query(
            description=(
                "Jinja2 prompt template version. "
                f"Default: ``{DEFAULT_PROMPT_VERSION}``."
            ),
        ),
    ] = PromptVersion.V1,
) -> SessionEstimateResponse:
    """Run one multi-turn estimation against an existing session.

    :arg session_id: UUID from ``POST /sessions``.
    :arg transcript: User transcript for this turn.
    :arg store: Injected in-process session store.
    :arg estimation_service: Injected estimation conductor.
    :arg attachments: Optional uploaded files.
    :arg prompt_version: Template directory version.
    :return: Free-text estimation and prompt version.
    :raises HTTPException: 404 unknown session, 422 bad input, 502 provider errors.
    """
    request_id = str(uuid4())
    session = store.get(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown session_id: {session_id}",
        )

    version = prompt_version.value
    upload_list = attachments or []
    _trace.info(
        "session_estimate.user_input",
        request_id=request_id,
        endpoint="POST /api/v1/sessions/{session_id}/estimate",
        session_id=session_id,
        transcript=transcript,
        transcript_chars=len(transcript),
        attachment_count=len(upload_list),
        attachment_names=[item.filename for item in upload_list],
        prompt_version=version,
    )

    try:
        enriched, attachment_chars, uploaded = await _prepare_attachments(
            transcript=transcript,
            uploads=upload_list,
        )
        _text, result, observation = estimation_service.estimate_conversational(
            session,
            transcript=enriched,
            prompt_version=version,
            attachments=uploaded,
            attachment_bytes=attachment_chars,
        )
    except (AttachmentValidationError, AttachmentExtractionError) as exc:
        _trace.info(
            "session_estimate.attachment_rejected",
            request_id=request_id,
            session_id=session_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (InputGuardrailViolation, OutputGuardrailViolation) as exc:
        _trace.info(
            "session_estimate.guardrail_rejected",
            request_id=request_id,
            session_id=session_id,
            error_type=type(exc).__name__,
            error=str(exc),
            reason=getattr(exc, "reason", None),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:  # noqa: BLE001 - surface provider errors as 502
        _trace.exception(
            "session_estimate.model_error",
            request_id=request_id,
            session_id=session_id,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM provider error: {exc}",
        ) from exc

    response = SessionEstimateResponse(
        text=result.estimation,
        prompt_version=version,
        project_metadata=session.metadata,
    )
    _trace.info(
        "session_estimate.model_output",
        request_id=request_id,
        session_id=session_id,
        provider=result.provider,
        model=result.model,
        estimation=response.text,
        prompt_version=response.prompt_version,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        history_turns=session.history.turn_count,
        attachment_file_ids=[item.file_id for item in uploaded if item.file_id],
        project_metadata=session.metadata.model_dump(),
        turn_index=observation.turn_index,
        latency_ms=result.latency_ms,
        cost_usd=result.cost_usd,
    )
    return response


async def _prepare_attachments(
    *,
    transcript: str,
    uploads: list[UploadFile],
) -> tuple[str, int, list[UploadedAttachment]]:
    """Apply Path B (default) or Path A attachment handling.

    :arg transcript: Raw user transcript.
    :arg uploads: Optional multipart files.
    :return: Enriched transcript, attachment char/byte count, Path A uploads.
    :raises AttachmentValidationError: Path A validation failure.
    :raises AttachmentExtractionError: Path B extraction failure.
    """
    settings = get_settings()
    path = (settings.attachment_path or "b").strip().lower()
    if not uploads:
        return transcript, 0, []

    raw_files: list[tuple[str, bytes, str | None]] = []
    for upload in uploads:
        data = await upload.read()
        raw_files.append(
            (upload.filename or "attachment.bin", data, upload.content_type)
        )

    if path == "a":
        uploaded = upload_attachments(files=raw_files, settings=settings)
        return transcript, sum(len(raw) for _name, raw, _mime in raw_files), uploaded

    extracted: list[tuple[str, str]] = []
    total_chars = 0
    for filename, raw, _mime in raw_files:
        try:
            text = extract_text(
                filename=filename,
                content=raw,
                max_chars=settings.max_attachment_chars,
            )
        except UnsupportedAttachmentError as exc:
            raise AttachmentExtractionError(exc.filename, exc.message) from exc
        if text:
            extracted.append((filename, text))
            total_chars += len(text)
    enriched = enrich_transcript(transcript=transcript, attachments=extracted)
    return enriched, total_chars, []


@router.post(
    "/sessions/{session_id}/estimate-acb",
    response_model=ACBResponse,
    status_code=status.HTTP_200_OK,
    summary="Multi-turn estimate with Actor-Critic-Boss",
    description=(
        "Same multipart contract as ``/estimate``, but routes the draft through "
        "Critic review and Boss orchestration. Returns an ``acb`` audit trace."
    ),
    response_description="Estimation plus ACB trace and project metadata.",
    responses={
        status.HTTP_200_OK: {
            "description": "ACB estimation completed.",
            "model": ACBResponse,
        },
        status.HTTP_404_NOT_FOUND: {
            "description": "Unknown ``session_id``.",
            "model": ErrorResponse,
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid transcript or attachment.",
            "model": ErrorResponse,
        },
        status.HTTP_502_BAD_GATEWAY: {
            "description": "Upstream LLM failure.",
            "model": ErrorResponse,
        },
    },
)
async def estimate_session_acb(
    session_id: str,
    transcript: Annotated[
        str,
        Form(
            description="Meeting / project transcript for this turn.",
            min_length=_MIN_TRANSCRIPT_LENGTH,
            max_length=_MAX_TRANSCRIPT_LENGTH,
        ),
    ],
    store: Annotated[SessionStore, Depends(get_session_store)],
    estimation_service: Annotated[
        EstimationService,
        Depends(get_estimation_service),
    ],
    attachments: Annotated[
        list[UploadFile] | None,
        File(description="Optional complementary documents."),
    ] = None,
    prompt_version: Annotated[
        PromptVersion,
        Query(description="Jinja2 prompt template version."),
    ] = PromptVersion.V1,
) -> ACBResponse:
    """Run a multi-turn estimate through Actor-Critic-Boss.

    :arg session_id: UUID from ``POST /sessions``.
    :arg transcript: User transcript for this turn.
    :arg store: Injected session store.
    :arg estimation_service: Injected estimation conductor.
    :arg attachments: Optional uploads (Path B by default).
    :arg prompt_version: Template version.
    :return: Estimation plus ACB trace.
    :raises HTTPException: 404/422/502 mapped errors.
    """
    session = store.get(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown session_id: {session_id}",
        )
    try:
        enriched, attachment_chars, _uploaded = await _prepare_attachments(
            transcript=transcript,
            uploads=attachments or [],
        )
        text, result, observation, trace = estimation_service.estimate_with_acb(
            session,
            transcript=enriched,
            prompt_version=prompt_version.value,
            attachment_bytes=attachment_chars,
        )
    except (AttachmentValidationError, AttachmentExtractionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (InputGuardrailViolation, OutputGuardrailViolation) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM provider error: {exc}",
        ) from exc
    return ACBResponse(
        text=text,
        prompt_version=prompt_version.value,
        project_metadata=session.metadata,
        acb=trace,
    )
