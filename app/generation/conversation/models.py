"""In-process data structures for the conversational estimator.

``ProjectMetadata`` is durable memory injected into the system prompt.
``ConversationHistory`` is the sliding chat window plus optional summary and
anchors from compression. ``Session`` binds both.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

# Default sliding-window size (overridable via Settings.session_max_turns).
MAX_TURNS = 6

MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    """One chat message in LiteLLM/OpenAI-compatible shape."""

    role: MessageRole
    content: str


class ProjectMetadata(BaseModel):
    """Facts about the project under estimation, kept outside the chat history.

    Memory (this model) is injected into the system prompt each turn. History
    is the sliding ``messages`` array sent to the LLM. Keeping them separate
    avoids losing durable project facts when old turns are trimmed.
    """

    project_name: str | None = Field(
        default=None,
        description="Agreed or inferred project name, if known.",
    )
    assumed_team_size: int | None = Field(
        default=None,
        ge=1,
        description="Assumed delivery team size in people, if known.",
    )
    mentioned_technologies: list[str] = Field(
        default_factory=list,
        description="Technologies mentioned so far in the conversation.",
    )
    agreed_scope: str | None = Field(
        default=None,
        description="Free-text summary of the agreed scope so far.",
    )


SystemPromptRenderer = Callable[[ProjectMetadata], str]


class ConversationHistory:
    """Bounded chat history with summary + anchors + sliding recent turns.

    ``append`` is a pure data operation. Eviction / anchor promotion / summary
    updates happen in ``app.generation.conversation.compression`` after each conversational
    turn. ``to_messages_list`` order is:

    ``[system?] + [summary envelope?] + anchors + recent turns``
    """

    def __init__(
        self,
        max_turns: int = MAX_TURNS,
        system_prompt: str | None = None,
    ) -> None:
        """Create an empty history with an optional system prompt.

        :arg max_turns: Maximum user/assistant pairs retained in the window.
        :arg system_prompt: Initial system content; omit or empty to leave unset.
        :return: None.
        :raises ValueError: If ``max_turns`` is less than 1.
        """
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self._max_turns = max_turns
        self._system: ChatMessage | None = None
        self.messages: list[ChatMessage] = []
        self.anchors: list[ChatMessage] = []
        self.summary: str | None = None
        if system_prompt:
            self.set_system_prompt(system_prompt)

    @property
    def max_turns(self) -> int:
        """Maximum number of user/assistant pairs retained in the window.

        :return: Configured turn limit.
        :raises: Does not raise under normal operation.
        """
        return self._max_turns

    @property
    def turn_count(self) -> int:
        """Number of complete user/assistant pairs currently in the window.

        :return: Approximate turn count from recent messages only.
        :raises: Does not raise under normal operation.
        """
        return (len(self.messages) + 1) // 2

    def set_system_prompt(self, content: str) -> None:
        """Replace the invariant system prompt.

        :arg content: Full system prompt text.
        :return: None.
        :raises ValueError: If ``content`` is empty or whitespace-only.
        """
        text = content.strip()
        if not text:
            raise ValueError("system prompt must be non-empty")
        self._system = ChatMessage(role="system", content=text)

    def append(self, role: MessageRole, content: str) -> None:
        """Append a user or assistant message (no eviction here).

        :arg role: Message role; must be ``user`` or ``assistant``.
        :arg content: Message body.
        :return: None.
        :raises ValueError: If ``role`` is ``system`` or ``content`` is empty.
        """
        if role == "system":
            raise ValueError("use set_system_prompt() for the system message")
        text = content.strip()
        if not text:
            raise ValueError("message content must be non-empty")
        self.messages.append(ChatMessage(role=role, content=text))

    def append_turn(self, user: str, assistant: str) -> None:
        """Append a complete user/assistant turn without compressing.

        :arg user: User message content.
        :arg assistant: Assistant reply content.
        :return: None.
        :raises ValueError: If either message is empty.
        """
        self.append("user", user)
        self.append("assistant", assistant)

    def to_messages_list(
        self,
        project_metadata: ProjectMetadata | None = None,
        *,
        render_system: SystemPromptRenderer | None = None,
    ) -> list[dict[str, str]]:
        """Return messages ready for a chat-completions API call.

        :arg project_metadata: Current session facts used to rebuild system text.
        :arg render_system: Callable ``ProjectMetadata -> system prompt``.
        :return: List of ``{"role", "content"}`` dicts.
        :raises ValueError: If ``render_system`` returns an empty system prompt.
        """
        if render_system is not None:
            self.set_system_prompt(render_system(project_metadata or ProjectMetadata()))
        out: list[dict[str, str]] = []
        if self._system is not None:
            out.append({"role": self._system.role, "content": self._system.content})
        if self.summary:
            out.append(
                {
                    "role": "user",
                    "content": (
                        "[Earlier conversation summary — the recent turns "
                        "below are the live thread]\n"
                        + self.summary
                    ),
                }
            )
        for anchor in self.anchors:
            out.append({"role": anchor.role, "content": anchor.content})
        out.extend({"role": m.role, "content": m.content} for m in self.messages)
        return out


@dataclass
class Session:
    """One estimation conversation: sliding history plus durable project facts."""

    session_id: str
    history: ConversationHistory = field(default_factory=ConversationHistory)
    metadata: ProjectMetadata = field(default_factory=ProjectMetadata)
    turn_index: int = 0
    last_turn_observed: dict[str, object] | None = None
    last_resolved_tier: str | None = None
    last_tier_rule: str | None = None
