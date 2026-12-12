"""Retrieval helpers: vector recall plus optional cross-encoder rerank."""

from app.generation.rag.retrieval.reranker import CrossEncoderReranker

__all__ = ["CrossEncoderReranker"]
