#!/usr/bin/env python3
"""Measure retrieval quality across the four Session 10 configurations.

Runs ``evals/golden_retrieval.json`` through ``retrieve()`` for:

    A  Vector  / no rerank
    B  Hybrid  / no rerank
    C  Vector  / rerank
    D  Hybrid  / rerank

Reports mean precision@5 and mean latency (ms) per config.

Method notes:
* Queries are embedded once; embedding latency is excluded from timings.
* A permissive distance threshold (2.0) avoids soft-fail truncating top-5.
* A chunk is relevant iff its ``budget_id`` is in the query annotations.
* Rerank path: recall top-50 → cross-encoder → top-5.

Usage (Postgres up, migration 0002 applied, corpus ingested, OPENAI_API_KEY set)::

    uv run python scripts/eval_retrieval_s10.py

Verify the reranker first::

    uv run python -m app.generation.rag.retrieval.verify_reranker
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.dependencies import get_embedder, get_reranker  # noqa: E402
from app.foundation.persistence.session import get_session_factory, init_engine  # noqa: E402
from app.generation.rag.retrieval.pipeline import retrieve  # noqa: E402

GOLDEN_PATH = ROOT / "evals" / "golden_retrieval.json"

CONFIGS = [
    ("A", "Vector", "No", "vector", False),
    ("B", "Hybrid", "No", "hybrid", False),
    ("C", "Vector", "Yes", "vector", True),
    ("D", "Hybrid", "Yes", "hybrid", True),
]

NO_FLOOR_THRESHOLD = 2.0
MEASURED_RUNS = 3


def precision_at_k(chunks, relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-k results whose budget is annotated relevant.

    :arg chunks: Retrieved chunks best-first.
    :arg relevant_ids: Hand-annotated budget ids.
    :arg k: Cutoff (precision@k).
    :return: Precision in ``[0, 1]``.
    :raises: Does not raise under normal operation.
    """
    top = chunks[:k]
    hits = sum(1 for chunk in top if chunk.budget_id in relevant_ids)
    return hits / k


async def _run_once(
    session,
    query_embedding,
    query_text,
    search_mode,
    rerank,
    settings,
    chunk_types,
    k,
):
    """Execute one retrieval call for timing/precision.

    :return: ``RetrievalResult``.
    :raises RetrievalError: Propagated from the pipeline.
    """
    return await retrieve(
        session,
        query_embedding,
        query_text=query_text,
        search_mode=search_mode,
        rerank=rerank,
        top_k=k,
        recall_k=settings.retrieval_recall_top_k,
        rerank_top_n=k,
        distance_threshold=NO_FLOOR_THRESHOLD,
        rrf_k=settings.rrf_k,
        chunk_types=chunk_types,
        settings=settings,
    )


async def main() -> int:
    """Run the A/B/C/D evaluation and print the markdown table.

    :return: Process exit code (``0`` on success, ``1`` on setup failure).
    :raises: Does not raise under normal operation (errors become exit codes).
    """
    settings = get_settings()
    init_engine(settings.database_url)
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    queries = golden["queries"]
    chunk_types = golden.get("chunk_types")
    k = int(golden.get("k", 5))

    embedder = get_embedder()
    if embedder is None:
        print("ERROR: embedder unavailable (OPENAI_API_KEY missing).", file=sys.stderr)
        return 1

    print(f"Embedding {len(queries)} golden queries (excluded from timings)...")
    embeddings = {q["id"]: embedder.embed_one(q["query"]) for q in queries}

    print("Warming up the cross-encoder (first load may download weights)...")
    get_reranker().load()

    results = {
        cfg[0]: {"precisions": [], "latencies_ms": [], "per_query": {}}
        for cfg in CONFIGS
    }
    empty_warning = False
    session_factory = get_session_factory()

    async with session_factory() as session:
        for cfg_id, _s, _r, search_mode, rerank in CONFIGS:
            for q in queries:
                relevant = set(q["relevant_budget_ids"])
                emb = embeddings[q["id"]]

                await _run_once(
                    session, emb, q["query"], search_mode, rerank, settings, chunk_types, k
                )
                samples: list[float] = []
                last = None
                for _ in range(MEASURED_RUNS):
                    started = time.perf_counter()
                    last = await _run_once(
                        session,
                        emb,
                        q["query"],
                        search_mode,
                        rerank,
                        settings,
                        chunk_types,
                        k,
                    )
                    samples.append((time.perf_counter() - started) * 1000.0)

                assert last is not None
                if not last.chunks:
                    empty_warning = True
                precision = precision_at_k(last.chunks, relevant, k)
                results[cfg_id]["precisions"].append(precision)
                results[cfg_id]["latencies_ms"].extend(samples)
                results[cfg_id]["per_query"][q["id"]] = precision

    _print_report(results, queries, k)
    if empty_warning:
        print(
            "\nWARNING: some configurations returned 0 chunks. Is the corpus "
            "ingested and migration 0002 applied?",
            file=sys.stderr,
        )
    return 0


def _print_report(results: dict, queries: list, k: int) -> None:
    """Print markdown summary tables for the PR / mail.

    :arg results: Per-config precision and latency buckets.
    :arg queries: Golden query dicts.
    :arg k: Precision cutoff.
    :return: None.
    :raises: Does not raise under normal operation.
    """
    print(f"\n## Retrieval evaluation — precision@{k} and latency\n")
    print(f"| Config | Search | Reranking | Precision@{k} | Latency (ms) |")
    print("| --- | --- | --- | --- | --- |")
    for cfg_id, search_label, rerank_label, _m, _rr in CONFIGS:
        bucket = results[cfg_id]
        mean_p = statistics.fmean(bucket["precisions"])
        mean_l = statistics.fmean(bucket["latencies_ms"])
        print(
            f"| {cfg_id} | {search_label} | {rerank_label} | {mean_p:.2f} | {mean_l:.1f} |"
        )

    print(f"\n### Per-query precision@{k}\n")
    header = "| Query | " + " | ".join(cfg[0] for cfg in CONFIGS) + " |"
    print(header)
    print("| --- | " + " | ".join("---" for _ in CONFIGS) + " |")
    for q in queries:
        row = [q["id"]] + [
            f"{results[cfg[0]]['per_query'][q['id']]:.2f}" for cfg in CONFIGS
        ]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
