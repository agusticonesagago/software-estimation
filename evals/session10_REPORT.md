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

### Notes from the run — why A≈B≈C≈D on precision

The flat table is **expected** on this toy benchmark, not a sign that hybrid/rerank are broken:

- **Tiny, clean corpus.** Only ~15 budgets / 39 short component chunks. Dense embeddings already separate domains (fintech vs healthcare vs IoT) with little lexical noise.
- **Simple, short queries.** Golden queries are one-liners that restate distinctive terms already in the chunk text (`OAuth`, `PSD2`, `FHIR`, `Stripe`). There is almost no paraphrase difficulty, multi-intent messiness, or long-tail vocabulary where FTS or a cross-encoder usually win.
- **Easy ranking problem.** Vector alone puts the right `budget_id`s in the top-5. Hybrid still fires (`lexical_hits` ≈ 7–12) and RRF/rerank reshuffle *which chunk* is first, but **budget-level precision@5** does not move.
- **Rerank cost with no headroom.** C/D spend ~2.2 s/query on a CPU cross-encoder over a pool that is already nearly correct — classic latency without measurable relevance gain.

Hybrid/rerank typically pay off on **harder** regimes: large noisy corpora, long messy transcripts, acronym/keyword mismatches, and near-duplicate distractors. This sample does not stress those failure modes.

## Conclusion

For **this** project setup I would ship **config A (vector, no rerank)** as the default:

1. On short, unambiguous sample queries, dense retrieval already saturates precision@5 (~0.76); B does not improve the metric even though the Spanish lexical branch works.
2. Rerank (C/D) does not buy relevance here and multiplies latency by ~1000× — not justified for interactive estimate flows on this corpus.
3. Keep hybrid + optional rerank behind flags for when the index grows and queries become longer/noisier; re-measure before promoting B/D.

## Config knobs (no code change)

| Env | Role |
| --- | --- |
| `RETRIEVAL_SEARCH_MODE=vector\|hybrid` | Dense-only vs RRF hybrid |
| `RERANKER_ENABLED=true\|false` | Cross-encoder on/off |
| `RETRIEVAL_RECALL_TOP_K=50` | Wide recall before rerank |
| `RERANK_TOP_N=5` | Keep after rerank |
| `RRF_K=60` | RRF smoothing |
