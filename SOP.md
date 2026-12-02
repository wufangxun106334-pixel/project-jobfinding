# JobFinding RAG Matcher — 4-Week SOP (`v0.2.0`)

> 代码与工程底座已升级至 `v0.2.0`（详细路线图见 `IMPROVEMENT_PLAN.md`）。每周按 SOP 走一遍：读懂对应文件 → 跑命令 → 核对 Expected → 完成「老爷 TODO」。

## 0. 环境准备（一次性）
```bash
cd ~/Documents/project-jobfinding
cp .env.example .env                     # 填 EMBEDDING_API_KEY（硅基流动，默认同时复用给 reranker）、DEEPSEEK_API_KEY
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
docker compose up -d db                  # pgvector/pgvector:pg16，同时建 jobs_test 库
.venv/bin/pytest -q                      # 离线测试（fake embedder + fake LLM + 真 pgvector），应 24 passed
```

---

## Week 1 — Embeddings + Vector DB + `/match` + Status
**Goal**：输入 CV，过滤过期与已处理岗位，返回 top-k JD。
**文件**：`app/config.py` `app/db.py` `app/embeddings.py` `app/ingest.py` `app/match.py` `app/main.py`

SOP
1. 收集 JD：GradIreland / 邮件里的 JD → 每条存 `data/jds/<id>.md`，YAML front-matter 写 `id/title/company/location/deadline/url/source`（格式见 README；空 `id:` / `title:` 会安全回落到文件名，空正文跳过避免 ghost job）。
2. 读 `app/db.py`：`jobs` 表（含 `status` / `content_hash` / `updated_at`）+ `chunks` 表，`embedding vector(dim)`，HNSW index `vector_cosine_ops` + `chunks(job_id)` / `jobs(status)` / `jobs(deadline)` 索引；`ensure_schema()` 仅首次初始化，避免每请求重复跑 DDL。
3. 读 `app/ingest.py`：先比对 SHA-256 `content_hash`（未改正文跳过 embedding 省钱并保留既有 `status`）；正文用 `RecursiveCharacterTextSplitter` 按 heading 切，`chunk_size=1200` 字符，overlap 200。
4. 用真实 embeddings 入库（硅基流动 `BAAI/bge-m3`，1024 dim）：
   ```bash
   .venv/bin/python -m app.ingest data/jds
   ```
5. 读 `app/match.py`：事务内动态执行 `set_config('hnsw.ef_search', ...)`（`>= HNSW_EF_SEARCH` 与 `k*8`）→ 过滤 `deadline IS NULL OR deadline >= today` 与 `exclude_statuses` → 取 `k×8` chunks → 按 `job_id` 取 max similarity → 可选调用 `rerank()` → 排序取 top-k。
6. 起服务与常用 CLI：
   ```bash
   .venv/bin/uvicorn app.main:app --reload     # http://localhost:8000/docs
   scripts/jf.sh match master_cv.md 5 true     # 支持 .md / .txt / .pdf 及 rerank 开关
   scripts/jf.sh status <job_id> applied       # GET /jobs & PATCH /jobs/{id}/status
   ```

**Expected**：`POST /match` 返回 k 个**不重复**、未过期（保留 `deadline=NULL` 的 rolling 岗）且未在 `exclude_statuses` 内的岗位；`body` 不出现在响应 JSON 中。
**JD keywords**：embeddings, vector DB, pgvector, HNSW ef_search, idempotent ingest, FastAPI, RAG
**易错点**：`EMBEDDING_DIM` 与 model 维度不一致（换 model 要先 `python -m app.reset_db` 再 ingest）；误把 `deadline IS NULL` 的 rolling 岗位过滤掉。
**老爷 TODO**：整理 `master_cv.md` 并放 ≥ 15–20 份真实 JD 进 `data/jds/`。

---

## Week 2 — Reranker API + Full-JD 诊断 + Verbatim 校验
**Goal**：用长文本 Reranker API 与完整 JD 输出防幻觉、可校准的结构化匹配诊断。
**文件**：`app/schemas.py` `app/rerank.py` `app/llm.py`（`app/tools.py` 保留作参考与单测兼容）

SOP
1. 读 `app/rerank.py`：默认 `RERANKER_PROVIDER=api` 调用 SiliconFlow `/v1/rerank`（`BAAI/bge-reranker-v2-m3`，支持 8192 tokens，传入前 `k*2` 候选的完整 `body`）；`RERANKER_API_KEY` 留空时自动复用 `EMBEDDING_API_KEY`；写入独立 `rerank_score` 不覆写 `score`，失败或缺 key 时优雅降级回 Stage-1 顺序。
2. 读 `app/schemas.py`：`MatchExplanation` 包含 `fit_score`（0–100）、`apply_verdict`（`Strong Apply` / `Tailor & Apply` / `Stretch` / `Skip`）、`hard_blockers`（`HardBlocker(requirement, jd_quote)`）、`visa_sponsorship`（`yes`/`no`/`unknown` + `visa_quote`）、`ats_keyword_gaps`、`missing_skills`、`reason`、`deadline`、`expired`。
3. 读 `app/llm.py`：
   - **Full-JD + Static Prefix Caching**：Top-8 岗位传完整 `body`（超出截断 2500 字），固定不变的 `<cv>` 放 User Prompt 最前部以命中 DeepSeek Context Caching。
   - **Deterministic Deadline & No Tool Loop**：直接从 DB metadata 注入 `deadline` / `expired` 并由服务端确定性覆写，移除冗余 `get_deadline` 工具循环。
   - **Structured Output & Verbatim Verification**：DeepSeek 开启 `response_format={"type": "json_object"}` + schema 约束；Claude 用 `output_config.format = json_schema`。`reconcile_and_sort()` 对齐 `job_id`、服务端核验 `jd_quote` / `visa_quote` 原文子串（不匹配即丢弃 blocker 或降级 `unknown`），并按统一决策键排序。
4. 真实调用：`.env` 填 `EMBEDDING_API_KEY` 与 `DEEPSEEK_API_KEY`，运行 `scripts/jf.sh match master_cv.md 5`。

**Expected**：返回合法且排序一致的诊断结果；虚假 quote 被服务端自动过滤；`data-analyst-greenbank`（`2026-11-15`）在 `include_expired=False` 时自动过滤，在 `include_expired=True` 时标 `expired: true`。
**JD keywords**：Cross-encoder reranking, DeepSeek context caching, structured output, verbatim grounding, LLM evaluation
**易错点**：在 `RERANKER_PROVIDER=api` 时忘记确认 `RERANKER_API_KEY` 或 `EMBEDDING_API_KEY` 已配置；将双栏 PDF 直接喂给 `pdftotext` 导致 CV 文本乱序（建议用 `.md`）。
**老爷 TODO**：用个人 `master_cv.md` 和真实 JD 跑通 1 次诊断，核对 `apply_verdict` 与 `hard_blockers` 准确度。

---

## Week 3 — Evaluation + Docker + CI + README
**Goal**：可量化、可复现、可展示。
**文件**：`app/metrics.py` `data/eval/` `tests/` `Dockerfile` `docker-compose.yml` `.github/workflows/ci.yml` `README.md`

SOP
1. 标注：在 `data/eval/cvs/` 放真实或代表性 CV，在 `labels.json` 为每份 CV 列出 relevant job ids，逐步积累至 ≥ 30 组判断。
2. 跑 eval，看 baseline：
   ```bash
   .venv/bin/pytest -s tests/test_eval.py        # 打印每份 CV 的 P@3 和 mean
   ```
3. 结合 `app/metrics.py` 中的 `precision_at_k`、`hard_blocker_precision` 与 `expired_leak_rate`，用真实 `bge-m3` + `bge-reranker-v2-m3` 记录基线填入 README 表格。
4. 一键起全栈：
   ```bash
   docker compose up -d --build
   docker compose exec api python -m app.ingest data/jds
   ```
5. 推到 GitHub → Actions 跑 `test`（pgvector service container + 离线测试）和 `docker` build。

**Expected**：CI 全绿（24 passed）；README 有真实基线数字。
**JD keywords**：precision@k, hard_blocker_precision, expired_leak_rate, PyTest, Docker, CI/CD, GitHub Actions
**易错点**：`.env` 或个人脚本被提交（已加入 `.gitignore`）；测试和开发共用一个库被 `TRUNCATE`（已分 `jobs` / `jobs_test`）。
**老爷 TODO**：完成真实 JD 基线评测并更新 README 表格。

---

## Week 4 — Frozen MLOps Reference (`ml/`, Optional)
**Goal**：保留微调与实验追踪代码作为 MLOps 能力展示；日常本地使用默认走 `RERANKER_PROVIDER=api`（`BAAI/bge-reranker-v2-m3`），无需在几十条样本上硬微调小模型。
**文件**：`ml/build_pairs.py` `ml/train_reranker.py` `ml/sagemaker_launch.py` `app/rerank.py`

SOP
1. 装 ML 依赖（需 Python 3.10–3.12，torch 暂无 3.15 wheel）：
   ```bash
   python3.12 -m venv .venv-ml && .venv-ml/bin/pip install -r requirements-ml.txt
   ```
2. 起 MLflow：`docker compose --profile ml up -d mlflow` → http://localhost:5000
3. 生成训练对与本地微调参考：
   ```bash
   python -m ml.build_pairs
   export MLFLOW_TRACKING_URI=http://localhost:5000
   python -m ml.train_reranker --test-cvs cv-swe --epochs 3
   ```
4. 若切换回本地微调权重：`.env` 中设 `RERANKER_PROVIDER=local` 并指向 `RERANKER_PATH=models/reranker`。
5. （可选，会产生费用）SageMaker：`python -m ml.sagemaker_launch --role <SageMakerRoleArn> --bucket <bucket> --test-cvs cv-swe`。

**JD keywords**：fine-tuning, cross-encoder, reranking, MLflow, experiment tracking, AWS SageMaker

---

## 简历 bullet（完成后填数字）
- Built a local RAG job-matching & CV diagnostic engine (FastAPI, pgvector HNSW, BGE-M3 + BGE-Reranker-v2-M3) with idempotent `content_hash` ingest, metadata/status deduplication, and precision@k = X on N labelled (CV, JD) pairs.
- Designed a grounded multi-provider LLM diagnostic pipeline (DeepSeek JSON-mode with static prefix caching / Claude JSON-schema) featuring verbatim quote verification for hard blockers & visa policy and deterministic deadline reconciliation.
- Built an offline evaluation & CI regression suite (22 PyTest checks with pgvector), alongside a frozen MLflow/SageMaker cross-encoder training reference and Docker Compose stack.
