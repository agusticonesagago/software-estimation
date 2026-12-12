"""Tolerant JSON extraction from free-text LLM responses."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def parse_model_json(raw: str, model: type[T]) -> T:
    """Parse a Pydantic model from model text (tolerates fenced JSON).

    :arg raw: Free-text LLM output that should contain a JSON object.
    :arg model: Target Pydantic model class.
    :return: Validated model instance.
    :raises ValueError: If JSON cannot be extracted or fails validation.
    """
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("Model output is not valid JSON.") from exc
    return model.model_validate(payload)
