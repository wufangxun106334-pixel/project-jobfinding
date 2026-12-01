# JobFinding RAG Matcher (`v0.2.0`)

Match a CV against graduate job descriptions (JDs) with a **RAG pipeline**: idempotent `content_hash` ingestion into **Postgres + pgvector** (HNSW with dynamic `HNSW_EF_SEARCH`), second-stage **SiliconFlow `BAAI/bge-reranker-v2-m3`** API reranking (up to 8192 tokens), and a **Full-JD LLM diagnostic engine** (**DeepSeek** by default, or **Claude** via Anthropic API / AWS Bedrock) outputting grounded structured diagnostics with verbatim quote verification, job status deduplication, and unified decision-score ranking.

## Architecture

```
                 ┌──────────── ingest (python -m app.ingest) ────────────────────┐
 data/jds/*.md → │ SHA-256 content_hash dedup → LangChain Splitter → BGE-M3      │
 (front-matter)  │ (SiliconFlow API) → Postgres + pgvector (HNSW, status, index) │
                 └───────────────────────────────────────────────────────────────┘

 POST /match          CV ─embed─► pgvector (dynamic hnsw.ef_search, status & deadline filter)
                      ─► max-sim per job ─► [bge-reranker-v2-m3 on top k·2 full JDs] ─► top-k

 POST /match/explain  top-k full JDs (static <cv> prefix) ─► DeepSeek (json_object) | Claude | Bedrock
                      ─► Pydantic validate (+1 retry) ─► reconcile_and_sort (verbatim quotes + DB truth)
```

| Layer | Tech |
|---|---|
| API | FastAPI (`v0.2.0`), Pydantic (`GET /health`, `GET /jobs`, `PATCH /jobs/{job_id}/status`, `POST /match`, `POST /match/explain`) |
| Retrieval | `BAAI/bge-m3` embeddings (`1024` dim, SiliconFlow / OpenAI-compat), Postgres + pgvector HNSW (`HNSW_EF_SEARCH`, `deadline IS NULL OR deadline >= today`, `exclude_statuses`) |
| Reranking | SiliconFlow `/v1/rerank` (`BAAI/bge-reranker-v2-m3`, default `rerank=True`, separate `rerank_score`, graceful fallback to Stage-1; local CrossEncoder optional) |
| Generation & Grounding | DeepSeek (`response_format=json_object`, static `<cv>` prefix caching) · Claude (`claude-sonnet-5-5`, JSON-schema constrained output) · AWS Bedrock; outputs `apply_verdict`, `hard_blockers` (verbatim `jd_quote`), `visa_sponsorship` (`visa_quote`), `ats_keyword_gaps`, `missing_skills`, reconciled against DB truth |
| Eval & CLI | `precision@k`, `hard_blocker_precision`, `expired_leak_rate`, PyTest (`22 passed` offline suite); `scripts/jf.sh` + `scripts/print_match.py` |
| Ops | Docker Compose, GitHub Actions CI (offline: fake embedder + fake LLM) |

## Quickstart

```bash
cp .env.example .env            # fill EMBEDDING_API_KEY (SiliconFlow), DEEPSEEK_API_KEY
docker compose up -d --build    # db + api on :8000
docker compose exec api python -m app.ingest data/jds
curl -s localhost:8000/match -H 'content-type: application/json' \
  -d '{"cv_text": "MSc Data Science, Python, PyTorch, NLP, RAG with pgvector", "k": 3}'
```

Swagger UI: http://localhost:8000/docs

### Local Dev & Daily CLI

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
docker compose up -d db
uvicorn app.main:app --reload
pytest -v -s                    # offline suite (fake embedder + fake LLM + real pgvector; 22 passed)

# Daily helper CLI
scripts/jf.sh start
scripts/jf.sh new acme-ml-2027
scripts/jf.sh ingest
scripts/jf.sh match master_cv.md 5 true        # accepts .md, .txt, or .pdf; rerank=true|false
scripts/jf.sh status acme-ml-2027 applied      # exclude from future daily matches
scripts/jf.sh stop
```

## Adding JDs

One markdown file per job in `data/jds/` (`id` and `title` safely fall back to the filename stem if left blank; empty bodies are skipped to prevent 0-chunk ghost jobs):

```markdown
---
id: acme-ml-2027
title: Graduate ML Engineer
company: Acme
location: London / Hybrid
deadline: 2027-01-31
url: https://...
source: gradireland   # or email
---
## Responsibilities
...
```

## Evaluation

`data/eval/labels.json` lists, per CV in `data/eval/cvs/`, the job ids a human judged relevant. `app/metrics.py` provides `precision_at_k`, `recall_at_k`, `hard_blocker_precision`, and `expired_leak_rate`; `tests/test_eval.py` enforces regression thresholds in CI.

| Setup | P@3 |
|---|---|
| Fake hashing embedder (CI), sample data | 0.78 |
| `BAAI/bge-m3` (SiliconFlow), sample data | 0.78 (ceiling 0.78: two CVs have only 2 relevant jobs) |
| Real personal benchmark (15–30 JDs + `bge-reranker-v2-m3`) | _Pending Step 0 dataset_ |

Changing embedding model or dimension: `python -m app.reset_db`, then re-ingest.

## Frozen MLOps Reference (`ml/`, optional)

> Daily local matching uses `RERANKER_PROVIDER=api` (`BAAI/bge-reranker-v2-m3`, reusing `EMBEDDING_API_KEY` when `RERANKER_API_KEY` is blank). The `ml/` fine-tuning pipeline is **frozen in place** as an MLOps portfolio reference rather than used in the daily loop.

```bash
pip install -r requirements-ml.txt               # Python 3.10–3.12
docker compose --profile ml up -d mlflow         # MLflow UI on :5000
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m ml.build_pairs
python -m ml.train_reranker --test-cvs cv-swe    # logs baseline vs fine-tuned P@k
```

On AWS: `python -m ml.sagemaker_launch --role <SageMakerRoleArn> --bucket <bucket>` (costs money; not run in CI).

## Roadmap

See [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) for the active phased roadmap (`Step 0`–`Step 5`), including clipboard JD auto-extraction (`pbpaste | jf add`), skill alias canonicalization, and `master_cv.md` targeted bullet tailoring.
