"""When to compress, what to compress, and what to keep verbatim.

After each conversational turn the policy:

1. While the sliding window exceeds ``max_turns * 2`` messages, peel the
   oldest user/assistant pair.
2. Promote anchor pairs into ``history.anchors``; otherwise queue for summary.
3. Fold non-anchor evictions into ``history.summary``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import structlog

from app.generation.conversation.compression.anchors import AnchorDetector
from app.generation.conversation.compression.summarizer import CumulativeSummarizer
from app.generation.conversation.models import ChatMessage, ConversationHistory

if TYPE_CHECKING:
    from app.foundation.llm.service import LLMService

log = structlog.get_logger()


class CompressionPolicy:
    """Mutate history: promote anchors and absorb the rest into the summary."""

    def __init__(
        self,
        *,
        anchor_detector: AnchorDetector,
        summarizer: CumulativeSummarizer,
    ) -> None:
        """Wire detector and summarizer.

        :arg anchor_detector: Classifies user turns as durable commitments.
        :arg summarizer: Builds the rolling summary for non-anchor evictions.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.anchor_detector = anchor_detector
        self.summarizer = summarizer

    def should_compress(self, history: ConversationHistory) -> bool:
        """Return whether the sliding window is over capacity.

        :arg history: Conversation history under inspection.
        :return: ``True`` when compression should run.
        :raises: Does not raise under normal operation.
        """
        return len(history.messages) > history.max_turns * 2

    def apply(self, history: ConversationHistory) -> None:
        """Mutate ``history`` in place. No-op when under the window cap.

        :arg history: Conversation history to compress.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        if not self.should_compress(history):
            return

        evicted_for_summary: list[ChatMessage] = []
        promoted_anchor_rules: list[list[str]] = []

        while len(history.messages) > history.max_turns * 2:
            if len(history.messages) < 2:
                break
            user_msg = history.messages[0]
            assistant_msg = history.messages[1]
            match = self.anchor_detector.detect(user_msg)
            if match.is_anchor:
                history.anchors.append(user_msg)
                history.anchors.append(assistant_msg)
                promoted_anchor_rules.append(match.matched_rules)
            else:
                evicted_for_summary.append(user_msg)
                evicted_for_summary.append(assistant_msg)
            del history.messages[:2]

        if evicted_for_summary:
            history.summary = self.summarizer.summarize(
                previous_summary=history.summary,
                evicted=evicted_for_summary,
            )

        log.info(
            "history_compressed",
            promoted_anchors=len(promoted_anchor_rules),
            anchor_rules=[rule for rules in promoted_anchor_rules for rule in rules],
            evicted_to_summary=len(evicted_for_summary),
            summary_chars=len(history.summary or ""),
            anchors_count=len(history.anchors),
            recent_messages=len(history.messages),
        )


def apply_compression(
    history: ConversationHistory,
    *,
    llm_service: LLMService | None = None,
    anchor_detection_mode: Literal["heuristic", "llm"] = "heuristic",
    use_llm_summarizer: bool = True,
) -> None:
    """Run one compression pass with default detector + summarizer wiring.

    :arg history: Conversation history to mutate.
    :arg llm_service: Optional LLM wrapper for the summarizer.
    :arg anchor_detection_mode: Detector strategy.
    :arg use_llm_summarizer: When ``False``, use extractive summary only.
    :return: None.
    :raises: Does not raise under normal operation.
    """
    detector = AnchorDetector(mode=anchor_detection_mode, llm_service=llm_service)
    summarizer = CumulativeSummarizer(
        llm_service=llm_service,
        use_llm=use_llm_summarizer,
    )
    CompressionPolicy(anchor_detector=detector, summarizer=summarizer).apply(history)
