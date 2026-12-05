"""CLI runner for the free-text golden dataset.

Usage::

    uv run python -m evals.run --mode actor --limit 3
    uv run python -m evals.run --mode actor --http http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.domain.schemas.estimation import EstimationRequest
from evals.dataset import GoldenCase, load_dataset
from evals.metrics import MetricResult, run_all_metrics

Mode = Literal["actor", "acb"]


def _post_actor_local(case: GoldenCase) -> tuple[str, float | None]:
    """Call in-process ``POST /api/v1/estimate``.

    :arg case: Golden case.
    :return: Estimation text and optional cost (None for HTTP JSON body).
    :raises RuntimeError: If the API returns a non-200 status.
    """
    client = TestClient(app)
    body = EstimationRequest(
        description=case.transcript[:2000],
        project_type=case.project_type,  # type: ignore[arg-type]
        detail_level=case.detail_level,  # type: ignore[arg-type]
        output_format=case.output_format,  # type: ignore[arg-type]
    )
    response = client.post("/api/v1/estimate", json=body.model_dump(mode="json"))
    if response.status_code != 200:
        raise RuntimeError(f"{case.id}: HTTP {response.status_code} {response.text}")
    payload = response.json()
    return str(payload["text"]), None


def _post_actor_http(case: GoldenCase, base_url: str) -> tuple[str, float | None]:
    """Call a live HTTP API for one golden case.

    :arg case: Golden case.
    :arg base_url: API base URL.
    :return: Estimation text and optional cost.
    :raises RuntimeError: If the API returns a non-200 status.
    """
    body = {
        "description": case.transcript[:2000],
        "project_type": case.project_type,
        "detail_level": case.detail_level,
        "output_format": case.output_format,
    }
    response = httpx.post(f"{base_url.rstrip('/')}/api/v1/estimate", json=body, timeout=120.0)
    if response.status_code != 200:
        raise RuntimeError(f"{case.id}: HTTP {response.status_code} {response.text}")
    payload = response.json()
    return str(payload["text"]), None


def run_suite(
    *,
    mode: Mode,
    limit: int | None,
    http_base: str | None,
) -> list[dict[str, Any]]:
    """Run golden cases and return per-case reports.

    :arg mode: ``actor`` (one-shot) or ``acb`` (same path for now / reserved).
    :arg limit: Optional max number of cases.
    :arg http_base: Optional live HTTP base URL.
    :return: List of case result dicts.
    :raises RuntimeError: On case HTTP failures.
    """
    _ = mode  # reserved for ACB golden wiring
    cases = load_dataset()
    if limit is not None:
        cases = cases[:limit]
    rows: list[dict[str, Any]] = []
    for case in cases:
        started = time.perf_counter()
        if http_base:
            text, cost = _post_actor_http(case, http_base)
        else:
            text, cost = _post_actor_local(case)
        elapsed_ms = (time.perf_counter() - started) * 1000
        metrics = run_all_metrics(case, text, cost_usd=cost)
        rows.append(
            {
                "id": case.id,
                "elapsed_ms": round(elapsed_ms, 1),
                "passed": all(item.passed for item in metrics),
                "metrics": [item.__dict__ for item in metrics],
                "text_preview": text[:180],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint.

    :arg argv: Optional argv override.
    :return: Process exit code (0 if all cases pass).
    :raises SystemExit: Never; returns int instead.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("actor", "acb"), default="actor")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--http", dest="http_base", default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = run_suite(mode=args.mode, limit=args.limit, http_base=args.http_base)
    for row in rows:
        flag = "PASS" if row["passed"] else "FAIL"
        print(f"{flag} {row['id']} ({row['elapsed_ms']} ms)")
        for metric in row["metrics"]:
            m = MetricResult(**metric)
            print(f"  - {m.name}: {'ok' if m.passed else 'no'} ({m.details})")
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
