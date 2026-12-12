# Session 10 — Hybrid retrieval + reranking

## Scope delivered

- Alembic `0002_session10_fts`: STORED `content_tsv` + GIN, regconfig **`spanish`**
- Lexical branch on the same `chunks` table (`ts_rank_cd`)
- RRF fusion by **positions** (`RRF_K`, default 60) — never cosine vs BM25 scores
- Cross-encoder integration (existing wrapper): recall **50** → rerank **5**, toggle via `RERANKER_ENABLED` / request `rerank`
- Four invocable configs (A/B/C/D) via `search_mode` × `rerank`

## How to measure

```bash
# 1) migrate + ingest sample corpus
alembic upgrade head
uv run python scripts/ingest_budgets_sample.py

# 2) verify reranker
uv run python -m app.generation.rag.retrieval.verify_reranker

# 3) run A/B/C/D eval (prints the table below)
uv run python scripts/eval_retrieval_s10.py
```

Golden set: `evals/golden_retrieval.json` (5 domain queries, hand-annotated `budget_id`s against `data/budgets_sample.json`).

## Results table (fill after running the eval)

| Config | Search | Reranking | Precision@5 | Latency (ms) |
| --- | --- | --- | --- | --- |
| A | Vector | No | _TBD_ | _TBD_ |
| B | Hybrid | No | _TBD_ | _TBD_ |
| C | Vector | Yes | _TBD_ | _TBD_ |
| D | Hybrid | Yes | _TBD_ | _TBD_ |

## Conclusion (draft — replace with measured numbers)

Argue from the table:

1. Does hybrid (B) beat vector (A) on precision@5 for these near-miss distractors?
2. Does rerank (C/D) lift precision enough to justify the extra latency vs A/B?
3. Pick one default for production **on this corpus**, not “D because it is newer”.

## Config knobs (no code change)

| Env | Role |
| --- | --- |
| `RETRIEVAL_SEARCH_MODE=vector\|hybrid` | Dense-only vs RRF hybrid |
| `RERANKER_ENABLED=true\|false` | Cross-encoder on/off |
| `RETRIEVAL_RECALL_TOP_K=50` | Wide recall before rerank |
| `RERANK_TOP_N=5` | Keep after rerank |
| `RRF_K=60` | RRF smoothing |
