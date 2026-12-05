"""Derive the audience tier at runtime from conversation context."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import structlog

from app.generation.conversation.models import ProjectMetadata

log = structlog.get_logger()


class Tier(str, Enum):
    """Audience framing for estimation prompts."""

    EXECUTIVE = "executive"
    PM = "pm"
    DEVELOPER = "developer"
    DEFAULT = "default"


@dataclass
class ResolutionContext:
    """Inputs available to tier predicates."""

    transcript: str
    metadata: ProjectMetadata
    override: Tier | None = None


@dataclass
class TierRule:
    """One named precedence rule in the tier chain."""

    name: str
    tier: Tier
    predicate: Callable[[ResolutionContext], bool]


_NDA_PATTERN = re.compile(
    r"\b(nda|non[- ]?disclosure|confidential|under embargo|legal hold)\b",
    re.IGNORECASE,
)
_REGULATORY_PATTERN = re.compile(
    r"\b(hipaa|gdpr|sox|pci[- ]?dss|fda|iso[- ]?27001|ccpa)\b",
    re.IGNORECASE,
)
_DEV_KEYWORDS_PATTERN = re.compile(
    r"\b(docker|kubernetes|k8s|microservice|microservices|terraform|iac|"
    r"helm|grpc|graphql|kafka|airflow|spark|rabbitmq)\b",
    re.IGNORECASE,
)


def _has_nda(ctx: ResolutionContext) -> bool:
    """True when NDA / confidentiality language appears.

    :arg ctx: Resolution context.
    :return: Whether the NDA rule matches.
    :raises: Does not raise under normal operation.
    """
    if _NDA_PATTERN.search(ctx.transcript):
        return True
    if ctx.metadata.agreed_scope and _NDA_PATTERN.search(ctx.metadata.agreed_scope):
        return True
    return False


def _has_regulatory_context(ctx: ResolutionContext) -> bool:
    """True when compliance frameworks are mentioned.

    :arg ctx: Resolution context.
    :return: Whether the regulatory rule matches.
    :raises: Does not raise under normal operation.
    """
    if _REGULATORY_PATTERN.search(ctx.transcript):
        return True
    if ctx.metadata.agreed_scope and _REGULATORY_PATTERN.search(
        ctx.metadata.agreed_scope
    ):
        return True
    for tech in ctx.metadata.mentioned_technologies:
        if _REGULATORY_PATTERN.search(tech):
            return True
    return False


def _is_small_team(ctx: ResolutionContext) -> bool:
    """True when assumed team size is at most two people.

    :arg ctx: Resolution context.
    :return: Whether the small-team rule matches.
    :raises: Does not raise under normal operation.
    """
    return (
        ctx.metadata.assumed_team_size is not None
        and ctx.metadata.assumed_team_size <= 2
    )


def _technical_audience(ctx: ResolutionContext) -> bool:
    """True when at least two distinct infra keywords appear.

    :arg ctx: Resolution context.
    :return: Whether the developer-audience rule matches.
    :raises: Does not raise under normal operation.
    """
    hits = _DEV_KEYWORDS_PATTERN.findall(ctx.transcript)
    return len({token.lower() for token in hits}) >= 2


_RULES: tuple[TierRule, ...] = (
    TierRule("nda_detected", Tier.EXECUTIVE, _has_nda),
    TierRule("regulatory_context", Tier.EXECUTIVE, _has_regulatory_context),
    TierRule("technical_audience", Tier.DEVELOPER, _technical_audience),
    TierRule("low_budget_pm", Tier.PM, _is_small_team),
)


def resolve_tier(
    *,
    transcript: str,
    metadata: ProjectMetadata,
    override: Tier | None = None,
) -> tuple[Tier, str]:
    """Return ``(tier, rule_name)`` with explicit override winning.

    :arg transcript: Current user transcript.
    :arg metadata: Durable project metadata.
    :arg override: Optional caller-forced tier.
    :return: Resolved tier and the rule name that fired.
    :raises: Does not raise under normal operation.
    """
    ctx = ResolutionContext(
        transcript=transcript,
        metadata=metadata,
        override=override,
    )
    if override is not None:
        log.info("tier_resolved", tier=override.value, rule="explicit_override")
        return override, "explicit_override"

    for rule in _RULES:
        try:
            if rule.predicate(ctx):
                log.info("tier_resolved", tier=rule.tier.value, rule=rule.name)
                return rule.tier, rule.name
        except Exception as exc:  # noqa: BLE001 - skip broken predicates
            log.warning(
                "tier_rule_predicate_failed",
                rule=rule.name,
                error_type=type(exc).__name__,
                error=str(exc)[:120],
            )

    log.info("tier_resolved", tier=Tier.DEFAULT.value, rule="default")
    return Tier.DEFAULT, "default"
