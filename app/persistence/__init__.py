"""Persistence layer (SQLAlchemy / pgvector) for documents and chunks."""

from app.persistence.models import Base, ChunkRow, DocumentRow
from app.persistence.session import dispose_engine, get_session, init_engine

__all__ = [
    "Base",
    "ChunkRow",
    "DocumentRow",
    "dispose_engine",
    "get_session",
    "init_engine",
]
