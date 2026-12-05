"""Typed golden cases + JSON loader for free-text estimations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ProjectTypeStr = Literal["mobile_app", "web_saas", "internal_tool", "data_pipeline"]
DetailLevelStr = Literal["summary", "medium", "detailed"]
OutputFormatStr = Literal["phases_table", "line_items", "narrative"]


class GoldenCase(BaseModel):
    """One transcript plus loose expectations around the free-text reply."""

    id: str = Field(min_length=3, max_length=64)
    transcript: str = Field(min_length=20, max_length=80_000)
    project_type: ProjectTypeStr = "web_saas"
    detail_level: DetailLevelStr = "medium"
    output_format: OutputFormatStr = "phases_table"
    expected_out_of_scope: bool = False
    expected_in_text: list[str] = Field(default_factory=list)
    expected_technologies_any_of: list[str] = Field(default_factory=list)
    min_text_chars: int = 40


_DEFAULT_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def load_dataset(path: Path | str | None = None) -> list[GoldenCase]:
    """Load golden cases from JSON.

    :arg path: Optional override path.
    :return: Validated golden cases.
    :raises FileNotFoundError: If the dataset file is missing.
    :raises ValidationError: If a case fails schema validation.
    """
    target = Path(path) if path else _DEFAULT_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(entry) for entry in raw]
