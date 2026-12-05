"""FastAPI dependency factories for shared singletons."""

from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.services.estimation import EstimationService
from app.services.llm_service import LLMService
from app.sessions.store import SessionStore, session_store


@lru_cache
def get_llm_service() -> LLMService:
    """Return the process-wide LLM wrapper.

    :return: Configured ``LLMService``.
    :raises: Does not raise under normal operation.
    """
    return LLMService(get_settings())


@lru_cache
def get_estimation_service() -> EstimationService:
    """Return the estimation conductor.

    :return: ``EstimationService`` wired with the shared LLM wrapper.
    :raises: Does not raise under normal operation.
    """
    return EstimationService(llm_service=get_llm_service())


def get_session_store() -> SessionStore:
    """Return the in-process conversational session store.

    :return: Shared ``SessionStore`` singleton.
    :raises: Does not raise under normal operation.
    """
    return session_store
