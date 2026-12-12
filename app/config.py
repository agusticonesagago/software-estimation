"""Application configuration loaded from environment variables."""

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(StrEnum):
    """Supported LLM providers routed through LiteLLM."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class Settings(BaseSettings):
    """Runtime settings for LLM provider selection and app environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    llm_provider: LLMProvider = LLMProvider.OPENAI
    llm_model: str | None = None
    app_env: str = "development"
    log_level: str = "DEBUG"
    database_url: str = Field(
        default="postgresql+asyncpg://estimator:estimator@localhost:5432/estimator",
        description=(
            "Async SQLAlchemy URL for Postgres + pgvector "
            "(env: DATABASE_URL)."
        ),
    )
    session_max_turns: int = Field(
        default=6,
        ge=1,
        description=(
            "Sliding-window size for multi-turn sessions: max user+assistant "
            "pairs retained in ConversationHistory (env: SESSION_MAX_TURNS)."
        ),
    )
    anchor_detection_mode: str = Field(
        default="heuristic",
        description=(
            "Anchor detector mode for compression: ``heuristic`` (default) "
            "or ``llm`` (falls back to heuristic until structured classify lands). "
            "Env: ANCHOR_DETECTION_MODE."
        ),
    )
    compression_use_llm_summarizer: bool = Field(
        default=True,
        description=(
            "When true, eviction uses an LLM cumulative summary; when false, "
            "uses extractive fallback only (env: COMPRESSION_USE_LLM_SUMMARIZER)."
        ),
    )
    redis_url: str | None = Field(
        default=None,
        description="Optional Redis URL for exact-match cache (env: REDIS_URL).",
    )
    cache_ttl: int = Field(
        default=86400,
        ge=1,
        description="Exact-match cache TTL in seconds (env: CACHE_TTL).",
    )
    semantic_cache_threshold: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description="Cosine threshold for semantic cache hits.",
    )
    semantic_cache_log_only: bool = Field(
        default=False,
        description="Score semantic hits but do not return them when true.",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model for semantic cache.",
    )
    max_attachment_chars: int = Field(
        default=60_000,
        ge=1000,
        description="Path B truncation cap for extracted attachment text.",
    )
    boss_max_iterations: int = Field(
        default=2,
        ge=1,
        description="Max Actor-Critic iterations for ACB estimates.",
    )
    attachment_path: str = Field(
        default="b",
        description=(
            "Session attachment strategy: ``b`` = local extract (Path B), "
            "``a`` = provider Files API (Path A). Env: ATTACHMENT_PATH."
        ),
    )
    input_guardrails_enabled: bool = Field(
        default=True,
        description=(
            "Run input guardrails (moderation when keyed, injection + PII "
            "heuristics) before LLM calls (env: INPUT_GUARDRAILS_ENABLED)."
        ),
    )
    output_guardrails_enabled: bool = Field(
        default=True,
        description=(
            "Reject empty estimation text from the model "
            "(env: OUTPUT_GUARDRAILS_ENABLED)."
        ),
    )

    # ---- RAG estimation / retrieval (Session 09–10 prerequisites) ----------
    reformulation_model: str | None = Field(
        default=None,
        description=(
            "Optional model override for transcript → EstimationQuery "
            "(env: REFORMULATION_MODEL). Defaults to LLM_MODEL."
        ),
    )
    rag_generation_model: str | None = Field(
        default=None,
        description=(
            "Optional model override for grounded Estimate generation "
            "(env: RAG_GENERATION_MODEL). Defaults to LLM_MODEL."
        ),
    )
    retrieval_top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Final vector retrieval size when not reranking (env: RETRIEVAL_TOP_K).",
    )
    retrieval_distance_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=2.0,
        description=(
            "Cosine distance ceiling for soft-fail retrieval "
            "(env: RETRIEVAL_DISTANCE_THRESHOLD)."
        ),
    )
    max_context_tokens: int = Field(
        default=8192,
        ge=512,
        description="Token budget for assembled <source> context (env: MAX_CONTEXT_TOKENS).",
    )
    idempotency_ttl: int = Field(
        default=86400,
        ge=1,
        description="TTL for estimate idempotency keys in seconds (env: IDEMPOTENCY_TTL).",
    )
    retrieval_search_mode: Literal["vector", "hybrid"] = Field(
        default="vector",
        description=(
            "Default retrieval mode: dense-only or dense+lexical RRF hybrid "
            "(env: RETRIEVAL_SEARCH_MODE)."
        ),
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        description="RRF smoothing constant for hybrid fusion (env: RRF_K).",
    )
    reranker_enabled: bool = Field(
        default=False,
        description=(
            "When true, wide recall is rescored with the cross-encoder "
            "(env: RERANKER_ENABLED). Toggle without code changes."
        ),
    )
    reranker_model: str = Field(
        default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        description="sentence-transformers cross-encoder id (env: RERANKER_MODEL).",
    )
    retrieval_recall_top_k: int = Field(
        default=50,
        ge=1,
        le=200,
        description=(
            "Candidate pool size before cross-encoder rerank / hybrid fusion "
            "(env: RETRIEVAL_RECALL_TOP_K)."
        ),
    )
    rerank_top_n: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Chunks kept after cross-encoder rerank (env: RERANK_TOP_N).",
    )

    default_openai_model: str = Field(default="gpt-4o-mini", exclude=True)
    default_anthropic_model: str = Field(
        default="claude-haiku-4-5-20251001", exclude=True
    )

    @model_validator(mode="after")
    def validate_provider_and_model(self) -> "Settings":
        """Ensure the active provider has a key and a resolved model id.

        :return: Validated settings instance with a concrete ``llm_model``.
        :raises ValueError: If the active provider API key is missing.
        """
        if self.llm_provider is LLMProvider.OPENAI:
            if not self.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY is required when LLM_PROVIDER=openai"
                )
            if not self.llm_model:
                self.llm_model = self.default_openai_model
        elif self.llm_provider is LLMProvider.ANTHROPIC:
            if not self.anthropic_api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic"
                )
            if not self.llm_model:
                self.llm_model = self.default_anthropic_model
        return self

    @property
    def resolved_model(self) -> str:
        """Return the concrete model id after validation.

        :return: Non-null LLM model identifier (without LiteLLM prefix).
        :raises AssertionError: If ``llm_model`` was not set by validation.
        """
        assert self.llm_model is not None
        return self.llm_model

    @property
    def litellm_model(self) -> str:
        """Return the LiteLLM model string ``provider/model``.

        If ``LLM_MODEL`` already includes a provider prefix (contains ``/``),
        it is returned unchanged so advanced users can pass routes like
        ``openai/gpt-4o-mini`` directly.

        :return: Model id accepted by ``litellm.completion``.
        :raises AssertionError: If ``llm_model`` was not set by validation.
        """
        model = self.resolved_model
        if "/" in model:
            return model
        return f"{self.llm_provider.value}/{model}"


@lru_cache
def get_settings() -> Settings:
    """Load and cache application settings from the environment.

    :return: Cached ``Settings`` instance.
    :raises ValidationError: If environment values fail Settings validation.
    """
    return Settings()


__all__ = ["LLMProvider", "Settings", "ValidationError", "get_settings"]
