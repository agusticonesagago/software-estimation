"""In-memory session store keyed by ``session_id``.

A plain ``dict[str, Session]``. Sessions exist only for the lifetime of this
process (enough for the multi-turn exercise before persistence lands).
"""

from __future__ import annotations

from uuid import uuid4

from app.generation.conversation.models import (
    MAX_TURNS,
    ConversationHistory,
    ProjectMetadata,
    Session,
)


class SessionStore:
    """Process-local registry of ``Session`` objects keyed by ``session_id``.

    No database or Redis: sessions exist only for the lifetime of this process.
    That is enough for the multi-turn exercise and keeps the boundary clear
    before adding persistence in a later module.
    """

    def __init__(self) -> None:
        """Create an empty in-memory store.

        :return: None.
        :raises: Does not raise under normal operation.
        """
        self._sessions: dict[str, Session] = {}

    def create(self, max_turns: int = MAX_TURNS) -> Session:
        """Allocate a new session with a UUID ``session_id``.

        :arg max_turns: Sliding-window size for the new conversation history.
        :return: Newly created ``Session``.
        :raises ValueError: If ``max_turns`` is less than 1.
        """
        session_id = str(uuid4())
        session = Session(
            session_id=session_id,
            history=ConversationHistory(max_turns=max_turns),
            metadata=ProjectMetadata(),
        )
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        """Return a session by id, or ``None`` if unknown.

        :arg session_id: Identifier returned by ``create``.
        :return: The ``Session`` or ``None``.
        :raises: Does not raise under normal operation.
        """
        return self._sessions.get(session_id)

    def require(self, session_id: str) -> Session:
        """Return a session or raise if it does not exist.

        :arg session_id: Identifier returned by ``create``.
        :return: The ``Session``.
        :raises KeyError: If ``session_id`` is not in the store.
        """
        session = self.get(session_id)
        if session is None:
            raise KeyError(f"unknown session_id: {session_id}")
        return session

    def delete(self, session_id: str) -> bool:
        """Remove a session if present.

        :arg session_id: Identifier to drop.
        :return: ``True`` if a session was removed, else ``False``.
        :raises: Does not raise under normal operation.
        """
        return self._sessions.pop(session_id, None) is not None

    def clear(self) -> None:
        """Drop every session (useful in tests).

        :return: None.
        :raises: Does not raise under normal operation.
        """
        self._sessions.clear()

    def __len__(self) -> int:
        """Return how many sessions are currently stored.

        :return: Session count.
        :raises: Does not raise under normal operation.
        """
        return len(self._sessions)


# Default process-wide store used by routers (still injectable in tests).
session_store = SessionStore()
