# Project JobFinding 改进方案（Local Personal Edition · 终稿）

> **核心定位**：本地个人自用求职工具，不考虑商业化多租户部署。所有改动严格围绕两个北极星指标推进：**投递 Match 比例**与**面试邀请转化率（Interview Callback Rate）**。

---

## 1. 定位与取舍（Positioning & Trade-offs）

- **唯一北极星指标**：
  1. **Match 精准度**：过滤已过期与硬门槛不符岗位，确保 Top-K 岗位具备真实胜率。
  2. **面试率提升**：从「被动打分器」升级为「简历定制与投递决策引擎」，减少 ATS 误杀。
- **做减法（Deprioritize）**：
  - 暂缓商业化基础设施：API Auth、CORS、Rate Limiting、Alembic 迁移、Prometheus/OpenTelemetry、Docker 安全加固。
- **冻结项（Frozen）**：
  - 保留 `ml/` 目录（`build_pairs.py`、`train_reranker.py`、`sagemaker_launch.py`、`ml/requirements.txt`）作为历史 MLOps 工程展示，**原地冻结不删除**；停止在几十条小样本上继续微调 22M 参数 `ms-marco-MiniLM-L-6-v2`（premature optimization）。

---

## 2. 实证核对后的核心痛点（Empirically Verified Findings）

| 模块 | 实证问题与机制细节 | 对求职效果的影响 |
|---|---|---|
| **CV 文本源** (`scripts/jf.sh`) | 仅支持 `pdftotext -layout`，双栏/表格排版简历会被拆成乱序串行文本。 | 上游输入失真，下游 Retrieval 与 Rerank 全部失效。 |
| **YAML 空字段** (`app/ingest.py`) | `id=str(meta.get("id", path.stem))` 遇空 `id:` 会产出字符串 `"None"`（非 `NULL`），导致多个文件互相 `ON CONFLICT` 静默覆盖；空 `title:` 产出 `None` 触发 `NOT NULL` 崩溃。 | 静默丢岗位或入库直接报错。 |
| **空正文 Ghost Job** (`app/ingest.py`) | 空 `body` 经 `split_text("")` 得 `[]`；`APIEmbedder`（`check_embedding_ctx_length=False`）循环 `range(0, 0, 32)` 发 **0 次 HTTP 请求**返回 `[]`；`FakeEmbedder` 同样返回 `[]`，生成 0 chunk 的 **ghost job**。 | 岗位进主表但永远无法被向量检索到。 |
| **HNSW `ef_search` GUC** (`app/match.py`, `app/db.py`) | 默认 `ef_search = 40` 而查询 `LIMIT = k * 8`（`k=20` 时 160）。且 PG `SET LOCAL ... = expr` 语法非法；在未加载 `vector.so` 的新会话上 `SHOW`/`current_setting` 会报未定义参数。必须 Python 侧算好 `ef` 后执行 `SELECT set_config('hnsw.ef_search', %s, true)`。 | `k > 5` 时静默只吐出约 40 个 chunk，严重截断召回。 |
| **连接与事务语义** (`app/db.py`) | `connect()` 每次请求都执行 `init_schema()` 并在末尾 `conn.commit()`，既制造冗余 DDL 锁又破坏调用方事务原子性。 | 影响吞吐与未来多表/批量事务一致性。 |
| **Reranker 闲置与截断** (`app/rerank.py`) | `MatchRequest.rerank` 默认 `False`、`models/reranker` 不存在时返回 `None`、`ImportError` 未捕获直接 500；若跑通还会用无界 logit 覆盖 Stage-1 `score`，且 MiniLM 上限仅 512 tokens。 | 精排路径未发挥作用且会损坏 Stage-1 分数口径。 |
| **LLM 上下文、Tool Loop 与环境变量** (`app/llm.py`, `app/config.py`) | 仅传 Top-3 chunk（约 900 tokens），漏看文末资质要求；`get_deadline` 工具循环在串行调用且 `k > 6` 时可能撞上限抛 500；`TOOLS` 含 OpenAI 专属 `"strict": True`；DeepSeek 漏传 `response_format={"type": "json_object"}`；`Settings` 缺少 `anthropic_api_key`，本地直接运行无法从 `.env` 注入 `os.environ`。 | 漏判 deal-breakers，延迟高且存在结构化输出校验失败风险。 |
| **分数口径与状态去重** (`app/schemas.py`, `scripts/print_match.py`) | 混用 cosine / logit / `fit_score`，展示按 Stage-1 排列；无 `jobs.status` 状态机，每天重复推荐相同岗位。 | 无法衡量与对比 Match 提升，且日常使用易疲劳。 |
| **精确技能分词** | Postgres `tsvector` 默认 `english` 配置会丢弃或切碎 `C++` / `C#` / `.NET` / `CI/CD`。 | 须采用 LLM 抽取 `skills text[]` + alias canonicalization + GIN 索引为主，`tsvector` 作兜底。 |

---

## 3. 分阶段实施路线图与量化验收标准（Roadmap & Quantified DoD）

> **预估总工时**：约 **6–8 天**（含单测与回归）。坚持「先建基线、先修 bug、再升级架构、最后做提效闭环」的原则。

| 阶段 | 核心内容 | 量化验收标准（Definition of Done） |
|---|---|---|
| **Step 0** | 定稿 `master_cv.md` + 收集 15–20 份真实 JD（后续滚到 30+）+ 落盘 3 项指标基线（`P@k`、`hard_blocker_precision`、`expired_leak_rate`） | README 记录 3 项真实基线数字；作为后续 smoke/regression 基准 |
| **Step 1a** | 纯 bugfix：空 YAML `id`/`title` 修复与批内校验、空正文跳过告警、`content_hash` 幂等、Python 侧算 `ef` + `set_config`、`init_schema()` 移至首次初始化与 `lifespan`、补齐 `chunks(job_id)`/`jobs(status)`/`jobs(deadline)` 索引、`_load()` 兜底 `ImportError`、`anthropic_api_key` 配置、`jf.sh` 支持 `.md/.txt` | `pytest` 全绿；`expired_leak_rate == 0`；二次 `ingest` 调用 Embedding 次数 = 0；全新 session 下 `search()` 通过 |
| **Step 1b** | 架构与上下文升级：SiliconFlow `/v1/rerank`（`BAAI/bge-reranker-v2-m3`，传完整 `body`，只 rerank 前 `k*2`，独立 `rerank_score`，失败优雅回退 Stage-1）、Top-5~8 传完整 JD、`Field(exclude=True)` 保持 API 精简、`<cv>` 置前命中 DeepSeek prefix caching（固定 `<job>` 顺序）、`jf.sh` 支持 `rerank` 参数 | `P@3` 不低于基线；rerank API 失败/无 key 时 `/match` 仍返回 200 并保持 Stage-1 顺序 |
| **Step 2** | 诊断 Rubric 与状态去重：移除冗余 `get_deadline` tool loop；DeepSeek 开启 `response_format={"type": "json_object"}`；轻量 2 字段 `HardBlocker(requirement, jd_quote)` + `Literal` 枚举；服务端空白归一化 verbatim 校验（不匹配即丢弃/降级）；`deadline IS NULL OR deadline >= :today`；`jobs.status` 状态机与 `GET /jobs`、`PATCH /jobs/{id}/status`、`exclude_statuses` 每日去重；统一决策分重排与 `reconcile_and_sort()` | `job_id` 1:1 对齐；虚假 `jd_quote` / `visa_quote` 被服务端自动过滤；同一 JD 标记 `applied`/`skipped` 后不再出现在默认推荐；`print_match.py` 按统一决策分展示 |
| **Step 3** | 低摩擦入库与精确技能检索：`pbpaste | jf add` LLM 结构化入库 + `content_hash` 幂等 + `skills text[]` / `must_haves text[]` alias canonicalization（`C++`/`cpp`、`.NET`/`dotnet`）+ GIN 索引混合检索（RRF 延后至评估集完备后调参） | 手工添加 5 份真实 JD 后技能抽取准确率 ≥ 90%（人工抽查） |
| **Step 4** | 面试率杠杆：`/tailor` 从 `master_cv.md` 定向改写 bullet，绑定「段落 anchor + 短 hash」lineage + Entity Consistency Check + 并排 diff；支持多版本 CV 路由 | 抽查 10 条改写 bullet，0 条出现 `master_cv.md` 之外的虚构技能或量化数字 |
| **Step 5** | 投递复盘与准备：高频 `missing_skills` 聚合统计、Cold Outreach 信与 borderline 追问提纲；结合真实 `interview` vs. `rejected` 人工复盘并微调 1–2 条 Prompt 判定规则 | 生成 1 份可直接使用的 outreach 信与面试提纲 |

---

## 4. 执行明细清单（Checklist）

### Step 0：评估集与个人真源（待老爷提供真实数据）
- [ ] 整理并定稿个人 `master_cv.md`（纯文本 Markdown，避免双栏 PDF 解析损坏）。
- [ ] 收集 15–20 份真实目标岗位的完整 JD（覆盖无 deadline 的 rolling 岗、带工签要求岗、带年限门槛岗）并逐步扩充至 30+。
- [ ] 使用真实 `BAAI/bge-m3` 跑通并记录 `P@k`、`hard_blocker_precision`、`expired_leak_rate` 基线。

### Step 1a：纯 Bugfix 与数据库底座
- [x] 修复 `app/ingest.py` 中空 YAML `id:`（`"None"` 撞车）与空 `title:`（`None` 崩溃），加入批内唯一性与非空校验。
- [x] `ingest()` 前置校验 `body` 非空并跳过（消除 0-chunk ghost job），引入 SHA-256 `content_hash` 幂等增量入库并保留已有 `status`。
- [x] 在 `app/db.py` 将 `init_schema()` 移出每请求 `connect()`，避免事务内提前 `commit()`；新增 `status`、`content_hash`、`updated_at` 列及 `chunks(job_id)`、`jobs(status)`、`jobs(deadline)` 索引；在 `app/reset_db.py` 同步清理 schema 缓存。
- [x] 在 `app/match.py` Python 侧计算 `ef = max(hnsw_ef_search, k * 8)` 并通过 `SELECT set_config('hnsw.ef_search', %s, true)` 生效（含新会话加载兼容测试）。
- [x] 在 `app/rerank.py` 捕获 `ImportError` 并移除 `@lru_cache` 对 `None` 的永久缓存。
- [x] 在 `app/config.py` 补全 `anthropic_api_key` 与 Reranker 配置；在 `app/metrics.py` 补充 `hard_blocker_precision` 与 `expired_leak_rate`。
- [x] 更新 `scripts/jf.sh` 支持 `.md` / `.txt` 简历直传及 `pdftotext` 存在性检查。

### Step 1b：长文本 Reranker API 与完整 JD 上下文
- [x] 在 `app/rerank.py` 接入 SiliconFlow `/v1/rerank`（`BAAI/bge-reranker-v2-m3`），使用完整 `body` 仅对前 `k * 2` 候选重排，独立写入 `rerank_score` 而不覆盖 `score`，异常/缺 key 时优雅降级为 Stage-1 顺序。
- [x] `JobMatch` 携带 `body: str = Field(default="", exclude=True)`（确认 `model_dump()` 与响应均排除全文）；`app/llm.py` 对 Top-8 岗位传完整 JD，`>8` 截断前 2500 字，并将不变的 `<cv>` 置前以命中 DeepSeek Prefix Caching。
- [x] `scripts/jf.sh` 支持可选 `rerank` 参数并透传至接口。

### Step 2：硬门槛诊断、防幻觉与状态去重
- [x] 移除 `app/llm.py` 中冗余的 `get_deadline` tool loop（保留 `app/tools.py` 兼容其单测），为 DeepSeek 开启 `response_format={"type": "json_object"}`。
- [x] 升级 `MatchExplanation`：`apply_verdict`（`Literal`）、`hard_blockers: list[HardBlocker(requirement, jd_quote)]`、`visa_sponsorship`（`Literal["yes", "no", "unknown"]`）+ `visa_quote`、`ats_keyword_gaps`、`missing_skills`。
- [x] 实现 `reconcile_and_sort()`：对齐 `job_id`、强制用 DB 事实覆盖 `deadline`/`expired`、服务端归一化子串核验 `jd_quote`/`visa_quote`（不匹配则丢弃 blocker 或降级 `visa_sponsorship="unknown"`）、按统一决策键降序排列。
- [x] 实现 `GET /jobs`、`PATCH /jobs/{job_id}/status`、`MatchRequest.exclude_statuses`（默认跳过 `applied / rejected / skipped / offer`）与 `include_expired=False`（`deadline IS NULL OR deadline >= :today`）；升级 `scripts/print_match.py` 与 `scripts/jf.sh status`。

### Step 3：低摩擦入库与精确技能检索（待实施）
- [ ] 实现 `pbpaste | jf add`：LLM 自动解析原始 JD 文本为 YAML front-matter + 标准化 `skills text[]` / `must_haves text[]` 并幂等入库。
- [ ] 引入技能 alias canonicalization（如 `C++`/`cpp`、`.NET`/`dotnet`、k8s/`kubernetes`）与 GIN 索引交并检索（RRF 权重待评估集完善后调优）。

### Step 4：Master CV 定制改写与多版本路由（待实施）
- [ ] 实现 `/tailor`：针对目标 JD 从 `master_cv.md` 选项目改写 bullet，绑定「段落 anchor + 短 SHA-1 hash」lineage，并通过 Entity Consistency Check 校验无未登记技能/数字后输出 diff。
- [ ] 支持多版本 CV 路由对比（`cv-ml` / `cv-swe` / `cv-data`）。

### Step 5：投递复盘与面试准备（待实施）
- [ ] 聚合高频 `missing_skills` 辅助补短板，生成定向 Cold Outreach 信与基于薄弱项的面试追问提纲。
- [ ] 基于积累的真实 `interview` / `rejected` 记录人工复盘，针对性调整 1–2 条 Prompt 判定规则。

### 冻结项（Archived / Frozen）
- [x] `ml/build_pairs.py`、`ml/train_reranker.py`、`ml/sagemaker_launch.py`、`ml/requirements.txt` 保持原地冻结，不改动、不删除。
