# JobFinding RAG Matcher

Match a CV against graduate job descriptions (JDs) with a **RAG pipeline**: vector retrieval in **pgvector**, an optional **fine-tuned cross-encoder reranker**, and an LLM (**DeepSeek** by default, **Claude** via Anthropic API / AWS Bedrock) generating structured, grounded explanations with **tool calling**.

## Architecture

```
                 ┌──────────── ingest (python -m app.ingest) ────────────┐
 data/jds/*.md → │ LangChain RecursiveCharacterTextSplitter → BGE-M3     │
 (front-matter)  │ (SiliconFlow API) → Postgres + pgvector (HNSW)        │
                 └───────────────────────────────────────────────────────┘

 POST /match          CV ─embed─► pgvector top-k·8 chunks ─► max-sim per job ─► [rerank] ─► top-k
 POST /match/explain  … top-k + evidence chunks ─► LLM (DeepSeek | Claude | AWS Bedrock)
                                                   ├─ tool: get_deadline(job_id)
                                                   └─ structured JSON ─► Pydantic validate (+1 retry)
```

| Layer | Tech |
|---|---|
| API | FastAPI, Pydantic |
| Retrieval | `BAAI/bge-m3` embeddings via any OpenAI-compatible API (LangChain; default SiliconFlow), Postgres + pgvector, HNSW cosine |
| Generation | Multi-provider: DeepSeek (default, OpenAI SDK) · Claude `claude-sonnet-5-5` (Anthropic SDK, JSON-schema constrained output) · AWS Bedrock |
| Rerank / fine-tuning | sentence-transformers cross-encoder, MLflow tracking, AWS SageMaker training job |
| Eval | precision@k on hand-labelled (CV, JD) pairs, PyTest |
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

### Local dev

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
docker compose up -d db
uvicorn app.main:app --reload
pytest -v -s            # offline: fake embedder + fake LLM, needs only the db container
```

## Adding JDs

One markdown file per job in `data/jds/`:

```markdown
---
id: acme-ml-2027
title: Graduate ML Engineer
company: Acme
deadline: 2027-01-31
url: https://...
source: gradireland   # or email
---
## Responsibilities
...
```

## Evaluation

`data/eval/labels.json` lists, per CV in `data/eval/cvs/`, the job ids a human judged relevant. `tests/test_eval.py` computes mean precision@k and fails CI if it drops below the threshold.

| Setup | P@3 |
|---|---|
| Fake hashing embedder (CI), sample data | 0.78 |
| `BAAI/bge-m3` (SiliconFlow), sample data | 0.78 (ceiling 0.78: two CVs have only 2 relevant jobs) |
| + fine-tuned reranker | _TODO_ |

Changing embedding model or dimension: `python -m app.reset_db`, then re-ingest.

## Fine-tuning the reranker (optional)

```bash
pip install -r requirements-ml.txt               # Python 3.10–3.12
docker compose --profile ml up -d mlflow         # MLflow UI on :5000
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m ml.build_pairs
python -m ml.train_reranker --test-cvs cv-swe    # logs baseline vs fine-tuned P@k
# then: POST /match {"rerank": true}
```

On AWS: `python -m ml.sagemaker_launch --role <SageMakerRoleArn> --bucket <bucket>` (costs money; not run in CI).

## Future work
- Hybrid search (BM25 + vectors), larger labelled set, LLM-as-judge eval of explanations
- Scheduled JD ingestion from email
