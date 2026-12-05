#!/usr/bin/env python3
"""Session 09 pre-work — client-only RAG trace over a raw meeting transcript.

Step 1 embeds the full transcript with ``text-embedding-3-small`` (same model
as ingest). There is no HTTP endpoint that returns raw vectors, so OpenAI is
called directly.

Step 2 POSTs the transcript to ``POST /search`` (k=5). If the text exceeds the
API ``query`` max length (2000), the script also retries with a truncated query
and prints both outcomes.

Usage (stack up + corpus ingested first)::

    docker compose up -d --build
    uv run alembic upgrade head
    uv run python scripts/ingest_budgets_sample.py --base-url http://localhost:8080
    uv run python examples/trace_s09.py examples/transcripts/02_ambiguous.txt
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI

_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_TRANSCRIPT = "examples/transcripts/02_ambiguous.txt"
TOP_K = 5
# Must match ``SearchRequest.query`` max_length in app.generation.rag.schemas.
SEARCH_QUERY_MAX_CHARS = 2000


def base_url() -> str:
    """Resolve the estimator API base URL.

    :return: Base URL without trailing slash.
    :raises: Does not raise under normal operation.
    """
    return os.environ.get(
        "ESTIMATE_API_BASE_URL",
        os.environ.get("ESTIMATOR_BASE_URL", "http://localhost:8080"),
    ).rstrip("/")


def embed_transcript(text: str) -> list[float]:
    """Embed the whole transcript with the ingest embedding model.

    :arg text: Full transcript text.
    :return: Embedding vector.
    :raises openai.OpenAIError: When the Embeddings API fails.
    """
    client = OpenAI()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def print_vector_stats(transcript_path: Path, text: str, vector: list[float]) -> None:
    """Print dimensionality, L2 norm, and first/last components.

    :arg transcript_path: Path to the transcript file.
    :arg text: Transcript contents.
    :arg vector: Embedding vector.
    :return: None.
    :raises: Does not raise under normal operation.
    """
    norm = math.sqrt(sum(component * component for component in vector))
    print("=" * 78)
    print("STEP 1 — embedding of the full transcript")
    print("=" * 78)
    print(f"transcript      : {transcript_path}")
    print(f"chars           : {len(text)}")
    print(f"model           : {EMBEDDING_MODEL}")
    print(f"dimensionality  : {len(vector)}")
    print(f"L2 norm         : {norm:.6f}")
    print(f"first component : {vector[0]:.6f}")
    print(f"last component  : {vector[-1]:.6f}")
    print()


def search(text: str) -> tuple[int, dict | str]:
    """POST ``/search`` and return status plus JSON body or raw text.

    :arg text: Query text.
    :return: ``(status_code, body)``.
    :raises httpx.HTTPError: On transport failures.
    """
    with httpx.Client(timeout=120.0) as client:
        response = client.post(
            f"{base_url()}/search",
            json={"query": text, "k": TOP_K},
        )
        try:
            body: dict | str = response.json()
        except Exception:  # noqa: BLE001 - keep raw text for the deliverable
            body = response.text
        return response.status_code, body


def print_search(label: str, status: int, body: dict | str) -> None:
    """Pretty-print one search attempt.

    :arg label: Human label for this attempt.
    :arg status: HTTP status code.
    :arg body: Parsed JSON or raw error text.
    :return: None.
    :raises: Does not raise under normal operation.
    """
    print("=" * 78)
    print(f"STEP 2 — POST /search  ({label}, k={TOP_K})")
    print("=" * 78)
    print(f"base_url        : {base_url()}")
    print(f"http_status     : {status}")
    if isinstance(body, dict) and "results" in body:
        print(f"search_time_ms  : {body.get('search_time_ms')}")
        print(f"results         : {len(body['results'])}")
        print()
        for rank, hit in enumerate(body["results"], start=1):
            meta = hit.get("metadata", {}) or {}
            sector = str(meta.get("client_sector", meta.get("sector", "?")))
            budget_id = str(meta.get("budget_id", "?"))
            preview = " ".join(str(hit.get("content", "")).split())[:140]
            print(
                f"  #{rank} chunk_id={hit.get('chunk_id')} "
                f"distance={hit.get('distance'):.4f} "
                f"sector={sector} budget_id={budget_id}"
            )
            print(f"      {preview}")
        print()
    print("--- raw JSON / body ---")
    print(json.dumps(body, ensure_ascii=False, indent=2) if isinstance(body, dict) else body)
    print()


def main(argv: list[str]) -> int:
    """Run the two-step trace and print raw outputs.

    :arg argv: CLI args; optional transcript path.
    :return: Process exit code.
    :raises SystemExit: Indirectly via return codes.
    """
    load_dotenv(_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: set OPENAI_API_KEY in the environment.", file=sys.stderr)
        return 1

    transcript_path = Path(argv[1]) if len(argv) > 1 else Path(DEFAULT_TRANSCRIPT)
    if not transcript_path.is_file():
        print(f"ERROR: transcript not found: {transcript_path}", file=sys.stderr)
        return 1

    text = transcript_path.read_text(encoding="utf-8")
    vector = embed_transcript(text)
    print_vector_stats(transcript_path, text, vector)

    status, body = search(text)
    print_search(f"full transcript ({len(text)} chars)", status, body)

    if len(text) > SEARCH_QUERY_MAX_CHARS:
        truncated = text[:SEARCH_QUERY_MAX_CHARS]
        status2, body2 = search(truncated)
        print_search(
            f"truncated to {SEARCH_QUERY_MAX_CHARS} chars (schema max_length)",
            status2,
            body2,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
