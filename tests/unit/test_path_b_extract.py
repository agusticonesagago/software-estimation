"""Unit tests for Path B local attachment extraction."""

from __future__ import annotations

import pytest

from app.foundation.attachments import enrich_transcript, extract_text
from app.foundation.attachments.extractor import UnsupportedAttachmentError


def test_extract_text_plain_markdown() -> None:
    """Decode markdown/text attachments without a parser.

    :return: None.
    :raises AssertionError: If text is not returned.
    """
    text = extract_text(
        filename="notes.md",
        content=b"# Brief\nInventory SaaS MVP",
        max_chars=1000,
    )
    assert "Inventory SaaS MVP" in text


def test_extract_text_rejects_exe() -> None:
    """Reject unsupported Path B extensions.

    :return: None.
    :raises AssertionError: If the wrong exception is raised.
    """
    with pytest.raises(UnsupportedAttachmentError):
        extract_text(filename="x.exe", content=b"MZ", max_chars=100)


def test_enrich_transcript_appends_sections() -> None:
    """Fence attachment text into the transcript.

    :return: None.
    :raises AssertionError: If fences are missing.
    """
    enriched = enrich_transcript(
        transcript="Build a portal.",
        attachments=[("brief.md", "Need SSO and CSV export.")],
    )
    assert "Build a portal." in enriched
    assert "--- attachment: brief.md ---" in enriched
    assert "Need SSO and CSV export." in enriched
