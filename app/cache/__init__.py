"""Optional caching backends (exact Redis / in-memory semantic)."""

from app.cache.semantic import EstimationSemanticCache

__all__ = ["EstimationSemanticCache"]
