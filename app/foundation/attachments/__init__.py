"""Attachment handling: Path A (Files API) and Path B (local extract)."""

from app.foundation.attachments.extractor import (
    AttachmentExtractionError,
    AttachmentValidationError,
    UnsupportedAttachmentError,
    UploadedAttachment,
    enrich_transcript,
    extract_text,
    upload_attachments,
    validate_attachment,
)

__all__ = [
    "AttachmentExtractionError",
    "AttachmentValidationError",
    "UnsupportedAttachmentError",
    "UploadedAttachment",
    "enrich_transcript",
    "extract_text",
    "upload_attachments",
    "validate_attachment",
]
