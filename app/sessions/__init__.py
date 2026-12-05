"""Conversational memory: store, models, and metadata refresh.

Two structures, separated on purpose:

- ``ProjectMetadata`` — durable facts (outside the sliding window)
- ``ConversationHistory`` — bounded chat transcript
"""

from app.sessions.metadata_extractor import merge_project_metadata
from app.sessions.models import (
    MAX_TURNS,
    ChatMessage,
    ConversationHistory,
    ProjectMetadata,
    Session,
)
from app.sessions.store import SessionStore, session_store

__all__ = [
    "MAX_TURNS",
    "ChatMessage",
    "ConversationHistory",
    "ProjectMetadata",
    "Session",
    "SessionStore",
    "merge_project_metadata",
    "session_store",
]
