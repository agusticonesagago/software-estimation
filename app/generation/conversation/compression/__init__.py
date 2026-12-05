"""Hybrid memory compression for long conversations.

Three pieces work together:

- ``AnchorDetector`` — durable commitments that must not be evicted
- ``CumulativeSummarizer`` — folds older non-anchor turns into a running summary
- ``CompressionPolicy`` — peels overflow pairs after each append
"""

from app.generation.conversation.compression.anchors import AnchorDetector, AnchorMatch
from app.generation.conversation.compression.policy import (
    CompressionPolicy,
    apply_compression,
)
from app.generation.conversation.compression.summarizer import CumulativeSummarizer

__all__ = [
    "AnchorDetector",
    "AnchorMatch",
    "CompressionPolicy",
    "CumulativeSummarizer",
    "apply_compression",
]
