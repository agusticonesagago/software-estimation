#!/usr/bin/env python3
"""Ingest every budget in ``data/budgets_sample.json`` via POST /embeddings/ingest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
_SAMPLE = _ROOT / "data" / "budgets_sample.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the sample ingest script.

    :arg argv: Optional argument list (defaults to ``sys.argv[1:]``).
    :return: Parsed namespace with ``base_url``.
    :raises SystemExit: If argument parsing fails.
    """
    parser = argparse.ArgumentParser(
        description="POST each sample budget to /embeddings/ingest."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("ESTIMATE_API_BASE_URL", "http://localhost:8080"),
        help="API base URL (default: ESTIMATE_API_BASE_URL or localhost:8080).",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=_SAMPLE,
        help="Path to budgets JSON array.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Ingest all sample budgets; skip duplicates (HTTP 409).

    :arg argv: Optional CLI arguments.
    :return: Process exit code (0 when every budget is created or already present).
    :raises SystemExit: Propagated from argument parsing failures.
    """
    load_dotenv(_ROOT / ".env")
    args = parse_args(argv)
    budgets = json.loads(args.sample.read_text(encoding="utf-8"))
    if not isinstance(budgets, list):
        print("Sample file must be a JSON array of budgets", file=sys.stderr)
        return 1

    base = str(args.base_url).rstrip("/")
    url = f"{base}/embeddings/ingest"
    created = 0
    skipped = 0

    with httpx.Client(timeout=120.0) as client:
        for budget in budgets:
            budget_id = budget.get("budget_id", "unknown")
            # Keep source_path tied to the sample file so EN/ES corpora can coexist.
            sample_key = args.sample.as_posix().replace("\\", "/")
            if "data/" in sample_key:
                sample_key = sample_key[sample_key.index("data/") :]
            source_path = f"{sample_key}#{budget_id}"
            payload = {
                "source_path": source_path,
                "document_type": "historical_budget",
                "content": budget,
            }
            response = client.post(url, json=payload)
            if response.status_code == 200:
                created += 1
                body = response.json()
                print(
                    f"OK  {source_path} -> document_id={body.get('document_id')} "
                    f"chunks={body.get('chunks_created')}"
                )
            elif response.status_code == 409:
                skipped += 1
                print(f"SKIP {source_path} (already ingested)")
            else:
                print(
                    f"ERR {source_path} HTTP {response.status_code}: {response.text}",
                    file=sys.stderr,
                )
                return 1

    print(f"Done. created={created} skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
