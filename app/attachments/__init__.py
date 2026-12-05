"""Attachment handling for conversational estimates (Path A).

Uploads go to the provider Files API / multimodal path — no local
``pypdf`` / ``python-docx`` extraction in this baseline.
"""

from app.attachments.extractor import (
    AttachmentValidationError,
    UploadedAttachment,
    upload_attachments,
    validate_attachment,
)

__all__ = [
    "AttachmentValidationError",
    "UploadedAttachment",
    "upload_attachments",
    "validate_attachment",
]
