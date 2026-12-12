"""Unit tests for tolerant JSON model parsing."""

from __future__ import annotations

import pytest

from app.generation.rag.json_parse import parse_model_json
from app.generation.rag.schemas import EstimationQuery


def test_parse_model_json_from_fenced_block() -> None:
    """Fenced JSON should be extracted and validated.

    :return: None.
    :raises AssertionError: If parsed fields are wrong.
    """
    raw = '```json\n{"function": "auth", "technologies": []}\n```'
    query = parse_model_json(raw, EstimationQuery)
    assert query.function == "auth"


def test_parse_model_json_rejects_invalid() -> None:
    """Non-JSON text should raise ValueError.

    :return: None.
    :raises AssertionError: If ValueError is not raised.
    """
    with pytest.raises(ValueError):
        parse_model_json("nope", EstimationQuery)
