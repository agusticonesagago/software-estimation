"""Async engine and session factory for PostgreSQL (persistence package)."""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def init_engine(database_url: str | None = None) -> AsyncEngine:
    """Create (or recreate) the process-wide async engine.

    :arg database_url: Optional override; defaults to ``Settings.database_url``.
    :return: The configured ``AsyncEngine``.
    :raises: Does not raise under normal operation.
    """
    global _engine, _session_factory
    url = database_url or get_settings().database_url
    _engine = create_async_engine(url, pool_pre_ping=True)
    _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
    return _engine


def dispose_engine() -> None:
    """Drop the process-wide engine references (tests / shutdown).

    :return: None.
    :raises: Does not raise under normal operation.
    """
    global _engine, _session_factory
    _engine = None
    _session_factory = None


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the session factory, initialising the engine if needed.

    :return: ``async_sessionmaker`` bound to the app engine.
    :raises RuntimeError: If the engine cannot be initialised.
    """
    global _session_factory
    if _session_factory is None:
        init_engine()
    if _session_factory is None:
        raise RuntimeError("Database session factory is not initialised")
    return _session_factory


async def get_session() -> AsyncIterator[AsyncSession]:
    """Yield an async SQLAlchemy session for FastAPI dependencies.

    :return: Async iterator yielding one ``AsyncSession``.
    :raises: Propagates database connection errors from the engine.
    """
    factory = get_session_factory()
    async with factory() as session:
        yield session
