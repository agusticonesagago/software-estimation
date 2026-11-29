#!/usr/bin/env python3
"""Run five representative semantic searches against POST /search."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

QUERIES: list[tuple[str, str]] = [
    (
        "direct_component",
        "REST API development with JWT authentication for financial sector",
    ),
    (
        "semantic_reformulation",
        "secure backend service with token-based access control for banking applications",
    ),
    (
        "out_of_domain",
        "mobile application for restaurant reservations",
    ),
    (
        "ambiguous",
        "integration with external system",
    ),
    (
        "specific_tech",
        "migration from monolith to microservices architecture using Kubernetes",
    ),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the query examples script.

    :arg argv: Optional argument list (defaults to ``sys.argv[1:]``).
    :return: Parsed namespace with ``base_url`` and ``k``.
    :raises SystemExit: If argument parsing fails.
    """
    parser = argparse.ArgumentParser(
        description="Call POST /search with five representative queries."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("ESTIMATE_API_BASE_URL", "http://localhost:8080"),
        help="API base URL (default: ESTIMATE_API_BASE_URL or localhost:8080).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of neighbours to request per query.",
    )
    return parser.parse_args(argv)


def _print_results(label: str, query: str, payload: dict[str, object]) -> None:
    """Pretty-print one search response to stdout.

    :arg label: Short query category label.
    :arg query: Original query text.
    :arg payload: Decoded JSON response from ``POST /search``.
    :return: None.
    :raises: Does not raise under normal operation.
    """
    print("=" * 72)
    print(f"[{label}]")
    print(f"Query: {query}")
    print(
        f"search_time_ms={payload.get('search_time_ms')}  "
        f"k={payload.get('k')}"
    )
    results = payload.get("results") or []
    if not isinstance(results, list) or not results:
        print("  (no results)")
        return
    for index, hit in enumerate(results, start=1):
        if not isinstance(hit, dict):
            continue
        content = str(hit.get("content", "")).replace("\n", " ")
        preview = content[:120]
        if len(content) > 120:
            preview += "…"
        distance = hit.get("distance")
        distance_txt = (
            f"{float(distance):.4f}" if isinstance(distance, (int, float)) else "?"
        )
        print(
            f"  {index}. chunk_id={hit.get('chunk_id')}  "
            f"distance={distance_txt}  "
            f"type={hit.get('chunk_type')}"
        )
        print(f"     {preview}")


def main(argv: list[str] | None = None) -> int:
    """Execute the five example searches and print ranked hits.

    :arg argv: Optional CLI arguments.
    :return: Process exit code (0 on success).
    :raises SystemExit: Propagated from argument parsing failures.
    """
    load_dotenv(_ROOT / ".env")
    args = parse_args(argv)
    base = str(args.base_url).rstrip("/")
    url = f"{base}/search"

    with httpx.Client(timeout=60.0) as client:
        for label, query in QUERIES:
            response = client.post(url, json={"query": query, "k": args.k})
            if response.status_code >= 400:
                print(f"ERROR [{label}] HTTP {response.status_code}: {response.text}")
                return 1
            _print_results(label, query, response.json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
