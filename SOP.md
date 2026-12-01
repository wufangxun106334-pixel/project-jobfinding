# JobFinding RAG Matcher — 4-Week SOP

> 代码已全部搭好。每周按 SOP 自己走一遍：读懂对应文件 → 跑命令 → 核对 Expected → 完成「老爷 TODO」。

## 0. 环境准备（一次性）
```bash
cd ~/Documents/project-jobfinding
cp .env.example .env                     # 填 EMBEDDING_API_KEY（硅基流动）、DEEPSEEK_API_KEY
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
docker compose up -d db                  # pgvector/pgvector:pg16，同时建 jobs_test 库
.venv/bin/pytest -q                      # 离线测试（fake embedder + fake LLM），应 12 passed
```

---

## Week 1 — Embeddings + Vector DB + `/match`
**Goal**：输入 CV，返回 top-k JD。
**文件**：`app/config.py` `app/db.py` `app/embeddings.py` `app/ingest.py` `app/match.py` `app/main.py`

SOP
1. 收集 JD：GradIreland / 邮件里的 JD → 每条存 `data/jds/<id>.md`，YAML front-matter 写 `id/title/company/deadline/url/source`（格式见 README）。
2. 读 `app/db.py`：`jobs` 表 + `chunks` 表，`embedding vector(dim)`，HNSW index `vector_cosine_ops`。
3. 读 `app/ingest.py`：LangChain `RecursiveCharacterTextSplitter`，先按 `## ` heading 切，`chunk_size=1200` 字符（≈300 tokens），overlap 200；每个 chunk 前加 `title at company` 头。
4. 用真实 embeddings 入库（硅基流动 `BAAI/bge-m3`，1024 dim，OpenAI-compatible API）：
   ```bash
   .venv/bin/python -m app.ingest data/jds
   ```
5. 读 `app/match.py`：取 `k×8` 个最近 chunks → 按 `job_id` 取 max similarity → 排序取 top-k。
6. 起服务手测：
   ```bash
   .venv/bin/uvicorn app.main:app --reload     # http://localhost:8000/docs
   ```

**Expected**：`POST /match` 返回 k 个**不重复**岗位，带 `score` 和 `evidence`。
**JD keywords**：embeddings, vector DB, pgvector, chunking, FastAPI, RAG (retrieval)
**易错点**：`EMBEDDING_DIM` 与 model 维度不一致（换 model 要先 `python -m app.reset_db` 再 ingest，代码会报错提醒）；没按 job 去重；key 写进代码。
**老爷 TODO**：放 ≥ 20 份真实 JD 进 `data/jds/`，删掉 `source: sample` 的示例。

---

## Week 2 — LLM 理由 + Structured Output + Tool Calling
**Goal**：每个岗位附 LLM（默认 DeepSeek）生成的结构化匹配理由。
**文件**：`app/schemas.py` `app/tools.py` `app/llm.py`

SOP
1. 读 `app/schemas.py`：`MatchExplanation`（`fit_score / matched_skills / missing_skills / reason / deadline / expired`），`extra="forbid"` → JSON schema `additionalProperties: false`。
2. 读 `app/tools.py`：`get_deadline` tool 定义（`strict: true`）+ handler；tool 出错返回 `is_error`，不让服务崩。
3. 读 `app/llm.py`：
   - **Prompt engineering**：`SYSTEM_PROMPT` 写清评分标准、「只基于给定 JD」、必须调用 `get_deadline`
   - **RAG augmentation**：只把 top-k 的 evidence chunks 放进 prompt（不是整份 JD）
   - **Tool-use loop**：`stop_reason == "tool_use"` → 执行 → 所有 `tool_result` 放**同一条** user message → 继续
   - **Structured output**：Claude 用 `output_config.format = json_schema`（constrained decoding，保证符合 schema）；DeepSeek 不支持严格 schema → schema 写进 prompt + `extract_json` 抽取。两者都用 Pydantic 校验，失败把错误回传重试 1 次
   - **Provider 切换**：`LLM_PROVIDER=deepseek`（默认，openai SDK + `base_url`）/ `anthropic`（server-side refusal fallback）/ `bedrock`（`AnthropicBedrockMantle`）/ `fake`
   - DeepSeek 的 tool loop：assistant 的 `tool_calls` → 每个结果一条 `role: "tool"` message（带 `tool_call_id`）→ 继续
4. 真实调用：`.env` 设 `LLM_PROVIDER=deepseek` 并填 `DEEPSEEK_API_KEY`，在 `/docs` 调 `POST /match/explain`。

**Expected**：返回合法 JSON；`data-analyst-greenbank`（deadline 2026-11-15）被标 `expired: true`。
**JD keywords**：LLM API, multi-provider abstraction, prompt engineering, structured output, tool calling, AWS Bedrock
**易错点**：DeepSeek 偶尔在 JSON 外加说明文字或 ```json 包裹（`extract_json` 已处理）；forced `tool_choice` 在 Claude Sonnet 5.5 会 400（只用 `auto` + prompt 引导）；tool results 拆成多条 message；不检查 `stop_reason == "refusal"`。
**老爷 TODO**：读几条真实输出，调 `SYSTEM_PROMPT` 的评分标准，直到你认同分数。

---

## Week 3 — Evaluation + Docker + CI + README
**Goal**：可量化、可复现、可展示。
**文件**：`data/eval/` `tests/` `Dockerfile` `docker-compose.yml` `.github/workflows/ci.yml` `README.md`

SOP
1. 标注：在 `data/eval/cvs/` 放 3–5 份不同方向的 CV，在 `labels.json` 为每份 CV 列出 relevant job ids，总共 ≥ 30 组 (CV, JD) 判断。
2. 跑 eval，看 baseline：
   ```bash
   .venv/bin/pytest -s tests/test_eval.py        # 打印每份 CV 的 P@3 和 mean
   ```
3. 用真实 embeddings 也跑一次（`EMBEDDING_PROVIDER=api`，用 dev DB），把两个数填进 README 表格。
4. 按 baseline 设 `tests/test_eval.py` 的 `THRESHOLDS`（略低于 baseline，作 regression guard）。
5. 一键起全栈：
   ```bash
   docker compose up -d --build
   docker compose exec api python -m app.ingest data/jds
   ```
6. 推到 GitHub → Actions 跑 `test`（pgvector service container + 离线测试）和 `docker` build。

**Expected**：CI 绿；README 有 precision@k 数字。
**JD keywords**：LLM evaluation, precision@k, PyTest, Docker, CI/CD, GitHub Actions
**易错点**：标注集太同质；CI 依赖真实 API（flaky + 花钱）；`.env` 被提交；测试和开发共用一个库被 `TRUNCATE`（已分 `jobs` / `jobs_test`）。
**老爷 TODO**：亲自完成 30 组标注；建 GitHub repo 并 push。

---

## Week 4 — Fine-tuning + MLflow + SageMaker
**Goal**：用标注数据微调 reranker，用 MLflow 证明提升。
**文件**：`ml/build_pairs.py` `ml/train_reranker.py` `ml/sagemaker_launch.py` `app/rerank.py`

SOP
1. 装 ML 依赖（需 Python 3.10–3.12，torch 暂无 3.15 wheel）：
   ```bash
   python3.12 -m venv .venv-ml && .venv-ml/bin/pip install -r requirements-ml.txt
   ```
2. 起 MLflow：`docker compose --profile ml up -d mlflow` → http://localhost:5000
3. 生成训练对：`python -m ml.build_pairs`（每份 CV × 每个 JD，label 1/0）
4. 本地微调（hold out 一份 CV 做 test，防止 data leakage）：
   ```bash
   export MLFLOW_TRACKING_URI=http://localhost:5000
   python -m ml.train_reranker --test-cvs cv-swe --epochs 3
   ```
5. 在 MLflow UI 对比 `baseline_precision_at_3` vs `finetuned_precision_at_3`。
6. 线上使用：`POST /match {"rerank": true}`（读 `models/reranker`）。
7. （可选，会产生费用）SageMaker：
   ```bash
   python -m ml.sagemaker_launch --role <SageMakerRoleArn> --bucket <bucket> --test-cvs cv-swe
   ```

**Expected**：fine-tuned P@3 ≥ baseline；MLflow 里有 params / metrics / model artifact。
**JD keywords**：fine-tuning, cross-encoder, reranking, MLflow, experiment tracking, AWS SageMaker
**易错点**：在训练集上评估（分数虚高）；样本太少 overfit；忘了 `MLFLOW_TRACKING_URI` 导致写到本地 `mlruns/`。
**老爷 TODO**：决定是否开 AWS 账号跑 SageMaker / Bedrock。

---

## 简历 bullet（完成后填数字）
- Built a RAG job-matching service (FastAPI, LangChain, pgvector, BGE-M3 embeddings) that ranks N JDs against a CV, reaching precision@3 = X on 30 hand-labelled pairs.
- Generated grounded, schema-validated match explanations through a multi-provider LLM layer (DeepSeek / Claude / AWS Bedrock) using tool calling and structured output.
- Fine-tuned a cross-encoder reranker (+Y precision@3), tracked in MLflow, with a SageMaker training job; containerised with Docker Compose and gated by GitHub Actions CI.
