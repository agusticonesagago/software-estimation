# Session 10 — Hybrid retrieval + reranking

## Scope delivered

- Alembic `0002_session10_fts`: STORED `content_tsv` + GIN, regconfig **`spanish`**
- Lexical branch on the same `chunks` table (`ts_rank_cd`, OR-fused tokens for chunk recall)
- RRF fusion by **positions** (`RRF_K`, default 60) — never cosine vs BM25 scores
- Cross-encoder integration (existing wrapper): recall **50** → rerank **5**, toggle via `RERANKER_ENABLED` / request `rerank`
- Four invocable configs (A/B/C/D) via `search_mode` × `rerank`
- Spanish corpus: `data/budgets_sample_es.json` (same IDs as the English sample)

## How to measure

```bash
# 1) migrate + ingest Spanish corpus
alembic upgrade head
uv run python scripts/ingest_budgets_sample.py --sample data/budgets_sample_es.json

# 2) verify reranker
uv run python -m app.generation.rag.retrieval.verify_reranker

# 3) run A/B/C/D eval (prints the table below)
uv run python scripts/eval_retrieval_s10.py
```

Golden set: `evals/golden_retrieval.json` (5 Spanish domain queries, hand-annotated `budget_id`s against `data/budgets_sample_es.json`).

## Results table

Measured 2026-12-12 against ingested `budgets_sample_es.json` (39 chunks), Docker API image, embeddings excluded from latency. Lexical branch now fires (`lexical_hits` ≈ 7–12 per query).

| Config | Search | Reranking | Precision@5 | Latency (ms) |
| --- | --- | --- | --- | --- |
| A | Vector | No | 0.76 | 3.3 |
| B | Hybrid | No | 0.76 | 7.1 |
| C | Vector | Yes | 0.76 | 2179.8 |
| D | Hybrid | Yes | 0.76 | 2170.1 |

### Per-query precision@5

| Query | A | B | C | D |
| --- | --- | --- | --- | --- |
| Q1 | 0.60 | 0.60 | 0.60 | 0.60 |
| Q2 | 1.00 | 1.00 | 1.00 | 1.00 |
| Q3 | 0.60 | 0.60 | 0.60 | 0.60 |
| Q4 | 1.00 | 1.00 | 1.00 | 1.00 |
| Q5 | 0.60 | 0.60 | 0.60 | 0.60 |

### Notes from the run

- With a Spanish corpus + Spanish FTS, hybrid logs non-zero `lexical_hits` and RRF receives both ranked lists.
- Precision@5 still stays flat across A–D on this golden set: dense retrieval already puts the annotated budgets in the top-5, so RRF/rerank reshuffle chunks without changing budget-level hits.
- Rerank (C/D) multiplies latency (~2.2s/query on CPU) with no precision@5 gain here.

## Conclusion

On **this** Spanish corpus and golden set I would keep **config A (vector, no rerank)** as the default:

1. Hybrid (B) proves the lexical branch works, but does not lift precision@5 vs vector alone.
2. Rerank (C/D) leaves precision@5 flat at 0.76 while adding ~2s/query — not justified as the default on this set.
3. Prefer hybrid when queries are keyword-heavy / acronym-heavy and the vector top-k is weak; re-measure on a larger Spanish corpus before promoting B/D.

## Config knobs (no code change)

| Env | Role |
| --- | --- |
| `RETRIEVAL_SEARCH_MODE=vector\|hybrid` | Dense-only vs RRF hybrid |
| `RERANKER_ENABLED=true\|false` | Cross-encoder on/off |
| `RETRIEVAL_RECALL_TOP_K=50` | Wide recall before rerank |
| `RERANK_TOP_N=5` | Keep after rerank |
| `RRF_K=60` | RRF smoothing |
