"""Anchor detection — which turns must survive eviction.

A turn becomes an anchor when it carries a durable commitment: signed
agreements, frozen scope, regulatory context, locked budgets. Default mode
is cheap regex (``heuristic``). Optional ``llm`` mode is reserved for later
wiring; without a structured LLM helper it falls back to heuristics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import structlog

from app.generation.conversation.models import ChatMessage

log = structlog.get_logger()

_HEURISTIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "nda",
        re.compile(
            r"\b(nda|non[- ]?disclosure|under embargo|legal hold)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "signed_contract",
        re.compile(
            r"\b(signed|countersigned)\s+(the\s+)?(contract|sow|msa|agreement)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scope_frozen",
        re.compile(
            r"\b(scope|backlog)\s+(is\s+)?(frozen|locked|final|fixed)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "budget_locked",
        re.compile(
            r"\b(budget|cap|ceiling)\s+(is\s+)?(locked|fixed|approved|capped)\s+at\b",
            re.IGNORECASE,
        ),
    ),
    (
        "compliance",
        re.compile(
            r"\b(hipaa|gdpr|sox|pci[- ]?dss|fda|iso[- ]?27001)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "deadline_hard",
        re.compile(r"\bhard\s+deadline\b|\bmust\s+go\s+live\s+by\b", re.IGNORECASE),
    ),
    (
        "contractual",
        re.compile(r"\bcontractually\s+(bound|required|obliged)\b", re.IGNORECASE),
    ),
    (
        "explicit_commitment",
        re.compile(
            r"\b(we|the (client|customer))\s+(agreed|committed)\s+to\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass
class AnchorMatch:
    """Result of an anchor check with the rule names that fired."""

    is_anchor: bool
    matched_rules: list[str] = field(default_factory=list)


class AnchorDetector:
    """Decide if a user turn deserves to survive eviction.

    :ivar mode: ``heuristic`` (default) or ``llm`` (falls back today).
    """

    def __init__(
        self,
        *,
        mode: Literal["heuristic", "llm"] = "heuristic",
        llm_service: object | None = None,
    ) -> None:
        """Create a detector.

        :arg mode: Detection strategy.
        :arg llm_service: Reserved for future LLM classification; unused now.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.mode = mode
        self.llm_service = llm_service

    def detect(self, message: ChatMessage) -> AnchorMatch:
        """Return the anchor decision for one user message.

        :arg message: User turn content.
        :return: Match with optional rule names.
        :raises: Does not raise under normal operation.
        """
        # LLM mode is opt-in later; keep heuristic until structured classify lands.
        return self._detect_heuristic(message)

    @staticmethod
    def _detect_heuristic(message: ChatMessage) -> AnchorMatch:
        """Match curated commitment phrases against message text.

        :arg message: User turn content.
        :return: Anchor match result.
        :raises: Does not raise under normal operation.
        """
        content = message.content or ""
        matched = [
            name for name, pattern in _HEURISTIC_PATTERNS if pattern.search(content)
        ]
        if matched:
            log.info(
                "anchor_detected",
                strategy="heuristic",
                rules=matched,
                content_chars=len(content),
            )
            return AnchorMatch(is_anchor=True, matched_rules=matched)
        return AnchorMatch(is_anchor=False)
