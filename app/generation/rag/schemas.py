"""Pydantic models for the budget embedding ingest and search pipeline."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ClientSector(StrEnum):
    """Closed set of client business sectors for budget metadata."""

    FINANCE = "finance"
    E_COMMERCE = "e-commerce"
    HEALTHCARE = "healthcare"
    INDUSTRIAL = "industrial"
    EDUCATION = "education"
    LOGISTICS = "logistics"
    MEDIA = "media"
    OTHER = "other"


class ComplexityLevel(StrEnum):
    """Relative complexity label for a budget component."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


EMBEDDING_DIMENSIONS = 1536
CHUNK_TYPE_BUDGET_COMPONENT = "budget_component"


class ClientMetadata(BaseModel):
    """Client organisation metadata attached to a historical budget."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Client organisation name.",
        examples=["FintechCorp"],
    )
    sector: ClientSector = Field(
        ...,
        description="Business sector used for filtering (not embedded alone).",
        examples=["finance"],
    )
    country: str = Field(
        ...,
        min_length=2,
        max_length=8,
        description="ISO-style country code.",
        examples=["ES"],
    )


class BudgetComponent(BaseModel):
    """One billable component inside a historical budget."""

    component_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Stable component identifier within the budget.",
        examples=["AUTH-001"],
    )
    name: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Short component title.",
        examples=["OAuth 2.0 authentication backend"],
    )
    description: str = Field(
        ...,
        min_length=1,
        max_length=8000,
        description="Detailed scope of the component.",
    )
    tech_stack: list[str] = Field(
        ...,
        min_length=1,
        description="Technologies used to implement this component.",
        examples=[["ruby_on_rails", "postgresql", "redis"]],
    )
    estimated_hours: int = Field(
        ...,
        ge=1,
        description="Estimated delivery hours for this component.",
        examples=[120],
    )
    complexity: ComplexityLevel = Field(
        ...,
        description="Relative complexity label.",
        examples=["high"],
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="Other ``component_id`` values this component depends on.",
    )


class Budget(BaseModel):
    """One normalised historical budget used as embedding source."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "budget_id": "BUD-2024-014",
                    "client_metadata": {
                        "name": "FintechCorp",
                        "sector": "finance",
                        "country": "ES",
                    },
                    "project_summary": (
                        "Mobile banking API with OAuth 2.0 authentication "
                        "and PSD2 compliance"
                    ),
                    "main_technology": "ruby_on_rails",
                    "year": 2024,
                    "total_estimated_hours": 480,
                    "components": [
                        {
                            "component_id": "AUTH-001",
                            "name": "OAuth 2.0 authentication backend",
                            "description": (
                                "Implementation of OAuth 2.0 flows with JWT "
                                "session management."
                            ),
                            "tech_stack": ["ruby_on_rails", "postgresql", "redis"],
                            "estimated_hours": 120,
                            "complexity": "high",
                            "dependencies": [],
                        }
                    ],
                }
            ]
        }
    )

    budget_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Unique budget identifier.",
        examples=["BUD-2024-014"],
    )
    client_metadata: ClientMetadata = Field(
        ...,
        description="Client organisation metadata.",
    )
    project_summary: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="One-line project summary.",
    )
    main_technology: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Primary technology / stack label for the project.",
        examples=["ruby_on_rails"],
    )
    year: int = Field(
        ...,
        ge=2000,
        le=2100,
        description="Budget year.",
        examples=[2024],
    )
    total_estimated_hours: int = Field(
        ...,
        ge=1,
        description="Sum of estimated hours across components.",
        examples=[480],
    )
    components: list[BudgetComponent] = Field(
        ...,
        min_length=1,
        description="Structural components; each becomes one chunk.",
    )


class ChunkMetadata(BaseModel):
    """Filterable fields that travel with a chunk but are not the embed text."""

    budget_id: str = Field(..., description="Parent budget id.")
    component_id: str = Field(..., description="Source component id.")
    client_sector: ClientSector = Field(..., description="Client sector.")
    main_technology: str = Field(..., description="Parent project main technology.")
    year: int = Field(..., description="Budget year.")
    complexity: ComplexityLevel = Field(..., description="Component complexity.")
    estimated_hours: int = Field(..., ge=1, description="Component estimated hours.")


class Chunk(BaseModel):
    """Text fragment ready to embed."""

    chunk_id: str = Field(
        ...,
        description="Traceable id ``{budget_id}::{component_id}``.",
        examples=["BUD-2024-014::AUTH-001"],
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Contextualised text that will be embedded.",
    )
    metadata: ChunkMetadata = Field(
        ...,
        description="Filterable metadata (not embedded as a separate vector).",
    )
    token_count: int = Field(
        ...,
        ge=0,
        description="Token count of ``text`` for ``text-embedding-3-small``.",
    )


class EmbeddedChunk(Chunk):
    """Chunk plus its dense embedding vector."""

    embedding: list[float] = Field(
        ...,
        min_length=EMBEDDING_DIMENSIONS,
        max_length=EMBEDDING_DIMENSIONS,
        description="Embedding vector (1536 dims for ``text-embedding-3-small``).",
    )


class IngestRequest(BaseModel):
    """HTTP body for ``POST /embeddings/ingest`` (persist to Postgres)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "source_path": "data/budgets/budget_2024_q1_fintech.json",
                    "document_type": "historical_budget",
                    "content": {
                        "budget_id": "BUD-2024-014",
                        "client_metadata": {
                            "name": "FintechCorp",
                            "sector": "finance",
                            "country": "ES",
                        },
                        "project_summary": (
                            "Mobile banking API with OAuth 2.0 and PSD2"
                        ),
                        "main_technology": "ruby_on_rails",
                        "year": 2024,
                        "total_estimated_hours": 120,
                        "components": [
                            {
                                "component_id": "AUTH-001",
                                "name": "OAuth 2.0 authentication backend",
                                "description": (
                                    "OAuth 2.0 flows with JWT session management."
                                ),
                                "tech_stack": [
                                    "ruby_on_rails",
                                    "postgresql",
                                    "redis",
                                ],
                                "estimated_hours": 120,
                                "complexity": "high",
                                "dependencies": [],
                            }
                        ],
                    },
                }
            ]
        }
    )

    source_path: str = Field(
        ...,
        min_length=1,
        max_length=1024,
        description="Stable logical path / key for this document (idempotency key).",
        examples=["data/budgets/budget_2024_q1_fintech.json"],
    )
    document_type: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Document type label stored on the ``documents`` row.",
        examples=["historical_budget"],
    )
    content: Budget = Field(
        ...,
        description="Full normalised budget JSON to chunk and embed.",
    )


class IngestResponse(BaseModel):
    """HTTP response for a successful persisted ingest."""

    document_id: int = Field(..., description="Primary key of the ``documents`` row.")
    chunks_created: int = Field(
        ...,
        ge=0,
        description="Number of ``chunks`` rows inserted for this document.",
    )
    embedding_dimension: int = Field(
        ...,
        description="Embedding width (1536 for ``text-embedding-3-small``).",
        examples=[1536],
    )
    ingestion_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Wall-clock duration of the ingest handler in milliseconds.",
    )


class DuplicateIngestResponse(BaseModel):
    """409 body when ``source_path`` was already ingested."""

    detail: str = Field(
        ...,
        description="Human-readable conflict message.",
        examples=["Document already ingested"],
    )
    document_id: int = Field(
        ...,
        description="Existing document primary key for this ``source_path``.",
    )


class SearchRequest(BaseModel):
    """HTTP body for ``POST /search``."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": "REST API with OAuth authentication for fintech sector",
                    "k": 5,
                }
            ]
        }
    )

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural-language search query to embed and compare.",
    )
    k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of nearest chunks to return.",
    )


class SearchHit(BaseModel):
    """One nearest-neighbour chunk in a search response."""

    chunk_id: int = Field(..., description="Primary key of the ``chunks`` row.")
    document_id: int = Field(..., description="Parent document primary key.")
    chunk_type: str = Field(..., description="Chunk type label.")
    content: str = Field(..., description="Stored chunk text.")
    distance: float = Field(
        ...,
        description="Cosine distance to the query embedding (lower is closer).",
    )
    metadata: dict[str, Any] = Field(
        ...,
        description="JSONB metadata stored with the chunk.",
    )


class SearchResponse(BaseModel):
    """HTTP response for ``POST /search``."""

    query: str = Field(..., description="Echo of the search query.")
    k: int = Field(..., description="Requested neighbour count.")
    search_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Wall-clock search duration in milliseconds.",
    )
    results: list[SearchHit] = Field(
        ...,
        description="Nearest chunks ordered by ascending cosine distance.",
    )


class ErrorResponse(BaseModel):
    """Generic error body for embedding pipeline failures."""

    detail: str = Field(..., description="Human-readable error message.")


# ---- Session 09 RAG estimation schemas ------------------------------------

Scale = Literal["small", "medium", "large", "unknown"]
Confidence = Literal["high", "medium", "low", "insufficient"]
Relevance = Literal["primary", "supporting", "tangential"]
Impact = Literal["high", "medium", "low"]


class EstimationQuery(BaseModel):
    """Structured brief distilled from a raw meeting transcript."""

    function: str = Field(description="Functional summary of the project.")
    technologies: list[str] = Field(
        default_factory=list,
        description="Technologies mentioned by the client.",
    )
    sector: str | None = Field(
        default=None,
        description="Client business sector when grounded in the transcript.",
    )
    scale: Scale = Field(
        default="unknown",
        description="Relative project scale inferred from the transcript.",
    )
    country: str | None = Field(
        default=None,
        description="Deployment / client country when stated.",
    )
    regulations: list[str] = Field(
        default_factory=list,
        description="Compliance regimes mentioned (e.g. GDPR).",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Hard constraints (budget, timeline, stack lock-in).",
    )


class RetrievedChunk(BaseModel):
    """One chunk returned by filtered / thresholded retrieval."""

    id: int = Field(..., description="Database primary key of the chunk.")
    content: str = Field(..., description="Chunk text content.")
    sector: str = Field(..., description="Client sector from chunk metadata.")
    project_year: int = Field(..., description="Budget year from chunk metadata.")
    chunk_type: str = Field(..., description="Chunk type label (e.g. budget_component).")
    distance: float = Field(description="Cosine distance (lower is closer).")
    budget_id: str | None = Field(
        default=None,
        description="Parent budget id from chunk metadata, when present.",
    )


class RetrievalResult(BaseModel):
    """Outcome of the retrieval stage."""

    chunks: list[RetrievedChunk] = Field(
        ...,
        description="Chunks kept after threshold (and optional rerank).",
    )
    low_confidence: bool = Field(
        description="True when no chunk crossed the distance threshold.",
    )
    candidates_evaluated: int = Field(
        ge=0,
        description="Chunks scored before applying the threshold / limit.",
    )


class SourceCitation(BaseModel):
    """A reference from the estimate back to a retrieved chunk."""

    source_id: int = Field(description="DB id of the cited chunk.")
    relevance: Relevance = Field(description="How central this source was.")
    used_for: str = Field(description="What this source contributed.")


class Assumption(BaseModel):
    """Estimate component not backed by a retrieved source."""

    description: str = Field(..., description="Assumption statement.")
    impact: Impact = Field(..., description="Impact of the assumption on the total.")
    rationale: str = Field(..., description="Why the assumption was needed.")


class TaskItem(BaseModel):
    """One concrete engineering task inside a functional module."""

    name: str = Field(..., description="Short task name.")
    description: str | None = Field(default=None, description="Task detail.")
    engineer_days: int = Field(ge=0, description="Effort in engineer-days.")
    sources: list[int] = Field(
        default_factory=list,
        description="Cited retrieved chunk ids.",
    )


class WorkModule(BaseModel):
    """Functional block grouping concrete tasks."""

    name: str = Field(..., description="Module name.")
    description: str | None = Field(default=None, description="Module summary.")
    tasks: list[TaskItem] = Field(
        default_factory=list,
        description="Tasks belonging to this module.",
    )


class Estimate(BaseModel):
    """Grounded estimate produced from retrieved historical budgets."""

    total_engineer_days: int | None = Field(
        default=None,
        description="Sum of task engineer-days; null when insufficient.",
    )
    modules: list[WorkModule] = Field(
        default_factory=list,
        description="Functional modules with tasks.",
    )
    duration_weeks: int | None = Field(
        default=None,
        description="Calendar duration estimate in weeks.",
    )
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description="Top-level source citations.",
    )
    assumptions: list[Assumption] = Field(
        default_factory=list,
        description="Ungrounded assumptions.",
    )
    confidence: Confidence = Field(
        ...,
        description="Estimate confidence including insufficient.",
    )
    reasoning: str = Field(description="How the estimate was derived.")
    insufficient_context_explanation: str | None = Field(
        default=None,
        description="Filled when confidence is insufficient.",
    )


class RetrievalRequest(BaseModel):
    """Payload for ``POST /v1/retrieval/search``."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query_text": "B2B payments marketplace with Stripe Connect for finance",
                    "top_k": 10,
                    "distance_threshold": 0.6,
                    "sectors": ["finance"],
                    "rerank": False,
                }
            ]
        }
    )

    query_text: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Natural-language search query to embed.",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=30,
        description="Maximum chunks to return.",
    )
    distance_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=2.0,
        description="Cosine distance ceiling for soft-fail.",
    )
    search_mode: Literal["vector", "hybrid"] | None = Field(
        default=None,
        description=(
            "Override settings.retrieval_search_mode: dense-only or "
            "dense+lexical RRF hybrid."
        ),
    )
    sectors: list[str] | None = Field(
        default=None,
        description="Optional client_sector allowlist.",
    )
    project_year_min: int | None = Field(
        default=None,
        ge=2010,
        le=2100,
        description="Inclusive minimum budget year.",
    )
    project_year_max: int | None = Field(
        default=None,
        ge=2010,
        le=2100,
        description="Inclusive maximum budget year.",
    )
    chunk_types: list[str] | None = Field(
        default=None,
        description="Optional chunk_type allowlist.",
    )
    rerank: bool | None = Field(
        default=None,
        description="Override settings.reranker_enabled for this request.",
    )


class EstimateRequest(BaseModel):
    """Payload for ``POST /v1/estimate/from-transcript``."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "transcript": (
                        "Client wants a B2B payments marketplace with Stripe Connect, "
                        "KYC onboarding, and SAP sync for a finance company in Germany. "
                        "They need BaFin-aware controls and a 6-month MVP."
                    ),
                    "idempotency_key": "demo-key-1",
                    "search_mode": "hybrid",
                    "rerank": False,
                }
            ]
        }
    )

    transcript: str = Field(
        ...,
        min_length=100,
        max_length=50_000,
        description="Raw client meeting transcript.",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=128,
        description="Optional key to reuse a prior estimate without re-running LLMs.",
    )
    search_mode: Literal["vector", "hybrid"] | None = Field(
        default=None,
        description="Override settings.retrieval_search_mode for this request.",
    )
    rerank: bool | None = Field(
        default=None,
        description="Override settings.reranker_enabled for this request.",
    )
