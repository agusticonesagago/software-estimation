"""Unit tests for the cross-encoder reranker wrapper."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.generation.rag.retrieval.reranker import CrossEncoderReranker
from app.generation.rag.retrieval.verify_reranker import main as verify_main


def test_score_returns_empty_for_no_documents() -> None:
    """Empty document list should short-circuit without loading the model.

    :return: None.
    :raises AssertionError: If scores are non-empty.
    """
    reranker = CrossEncoderReranker("fake-model")
    assert reranker.score("query", []) == []


def test_rerank_orders_by_descending_score() -> None:
    """Candidates should be reordered by predicted relevance.

    :return: None.
    :raises AssertionError: If order is wrong.
    """
    reranker = CrossEncoderReranker("fake-model")
    fake_model = MagicMock()
    fake_model.predict.return_value = [0.1, 0.9, 0.5]
    reranker._model = fake_model
    docs = [
        SimpleNamespace(content="a"),
        SimpleNamespace(content="b"),
        SimpleNamespace(content="c"),
    ]
    ranked = reranker.rerank("q", docs, top_n=2)
    assert [d.content for d in ranked] == ["b", "c"]


def test_from_settings_uses_configured_model() -> None:
    """``from_settings`` should read ``reranker_model``.

    :return: None.
    :raises AssertionError: If model name mismatches.
    """
    with patch(
        "app.generation.rag.retrieval.reranker.get_settings",
        return_value=SimpleNamespace(reranker_model="cross-encoder/test"),
    ):
        reranker = CrossEncoderReranker.from_settings()
    assert reranker.model_name == "cross-encoder/test"


def test_verify_reranker_ok() -> None:
    """Verify script should exit 0 when relevant doc scores higher.

    :return: None.
    :raises AssertionError: If exit code is not 0.
    """
    fake = MagicMock()
    fake.model_name = "m"
    fake.score.return_value = [0.9, 0.1]
    with patch(
        "app.generation.rag.retrieval.verify_reranker.CrossEncoderReranker.from_settings",
        return_value=fake,
    ):
        assert verify_main() == 0


def test_verify_reranker_bad_ranking() -> None:
    """Verify script should exit 2 when ranking is inverted.

    :return: None.
    :raises AssertionError: If exit code is not 2.
    """
    fake = MagicMock()
    fake.model_name = "m"
    fake.score.return_value = [0.1, 0.9]
    with patch(
        "app.generation.rag.retrieval.verify_reranker.CrossEncoderReranker.from_settings",
        return_value=fake,
    ):
        assert verify_main() == 2


def test_verify_reranker_load_failure() -> None:
    """Verify script should exit 1 when scoring raises.

    :return: None.
    :raises AssertionError: If exit code is not 1.
    """
    fake = MagicMock()
    fake.model_name = "m"
    fake.score.side_effect = RuntimeError("no weights")
    with patch(
        "app.generation.rag.retrieval.verify_reranker.CrossEncoderReranker.from_settings",
        return_value=fake,
    ):
        assert verify_main() == 1


def test_ensure_loaded_caches_model() -> None:
    """``load`` should instantiate CrossEncoder once.

    :return: None.
    :raises AssertionError: If CrossEncoder is constructed more than once.
    """
    import sys

    reranker = CrossEncoderReranker("fake-model")
    fake_cls = MagicMock(return_value=MagicMock())
    mock_mod = MagicMock()
    mock_mod.CrossEncoder = fake_cls
    with patch.dict(sys.modules, {"sentence_transformers": mock_mod}):
        reranker.load()
        reranker.load()
    fake_cls.assert_called_once_with("fake-model")


def test_rerank_empty_candidates() -> None:
    """Empty candidate list should return empty without scoring.

    :return: None.
    :raises AssertionError: If result is non-empty.
    """
    reranker = CrossEncoderReranker("fake-model")
    assert reranker.rerank("q", [], top_n=3) == []
