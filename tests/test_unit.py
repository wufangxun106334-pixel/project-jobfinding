from datetime import date
from pathlib import Path
import builtins

import httpx
import pytest

from app import llm, rerank
from app.config import Settings
from app.embeddings import FakeEmbedder
from app.ingest import JobDoc, chunk_job, ingest, make_splitter, parse_jd
from app.metrics import (
    expired_leak_rate,
    hard_blocker_precision,
    precision_at_k,
    recall_at_k,
)
from app.schemas import ExplanationList, HardBlocker, JobMatch, MatchExplanation

ROOT = Path(__file__).resolve().parents[1]


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 3) == 2 / 3
    assert precision_at_k(["a"], {"a"}, 0) == 0.0
    assert recall_at_k(["a", "b"], {"a", "z"}, 2) == 0.5
    assert hard_blocker_precision({"a", "b"}, {"a", "c"}) == 0.5
    assert expired_leak_rate([False, True, False, False]) == 0.25


def test_parse_and_chunk():
    job = parse_jd(ROOT / "data/jds/ml-engineer-acme.md")
    assert job.id == "ml-engineer-acme" and job.company == "Acme Analytics"
    chunks = chunk_job(job, make_splitter())
    assert chunks and all(c.startswith("Graduate Machine Learning Engineer at Acme") for c in chunks)


def test_parse_jd_blank_id_and_title_fallback(tmp_path):
    p = tmp_path / "custom-role.md"
    p.write_text(
        "\ufeff---\nid:\ntitle:   \ncompany:\ndeadline: not-a-date\n---\nPython backend role.\n",
        encoding="utf-8",
    )
    job = parse_jd(p)
    assert job.id == "custom-role"
    assert job.title == "custom-role"
    assert job.company is None
    assert job.deadline is None
    assert job.body == "Python backend role."


def test_ingest_rejects_duplicate_ids_and_skips_empty_body():
    dup = [JobDoc(id="j1", title="T1", body="abc"), JobDoc(id="j1", title="T2", body="def")]
    with pytest.raises(ValueError, match="Duplicate job id"):
        ingest(dup)
    assert ingest([JobDoc(id="empty-1", title="Empty", body="   \n  ")]) == 0


def test_fake_embedder_is_deterministic_and_normalised():
    e = FakeEmbedder(256)
    a, b = e.embed_query("Python PyTorch"), e.embed_query("Python PyTorch")
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-5


def test_llm_schema_is_strict():
    schema = ExplanationList.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["MatchExplanation"]["additionalProperties"] is False
    assert schema["$defs"]["HardBlocker"]["additionalProperties"] is False


def test_rerank_api_mocked_and_fallback(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json

        class _Resp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "results": [
                        {"index": 0, "relevance_score": 0.25},
                        {"index": 1, "relevance_score": 0.91},
                    ]
                }

        return _Resp()

    monkeypatch.setattr(
        rerank,
        "get_settings",
        lambda: Settings(
            reranker_provider="api",
            reranker_base_url="https://api.siliconflow.cn/v1",
            reranker_api_key="test-key",
            reranker_model="BAAI/bge-reranker-v2-m3",
        ),
    )
    monkeypatch.setattr(httpx, "post", fake_post)

    matches = [
        JobMatch(job_id="j1", title="Role 1", company="C1", score=0.88, body="Full body one"),
        JobMatch(job_id="j2", title="Role 2", company="C2", score=0.71, body="Full body two"),
    ]
    out = rerank.rerank("Python CV", matches)
    assert captured["url"] == "https://api.siliconflow.cn/v1/rerank"
    assert "Full body one" in captured["payload"]["documents"][0]
    assert [m.job_id for m in out] == ["j2", "j1"]
    assert out[0].rerank_score == 0.91 and out[0].score == 0.71
    assert out[1].rerank_score == 0.25 and out[1].score == 0.88

    # Graceful fallback on HTTP failure
    def boom(*_, **__):
        raise httpx.ConnectError("timeout")

    monkeypatch.setattr(httpx, "post", boom)
    fallback_matches = [
        JobMatch(job_id="a", title="A", score=0.9, body="body a"),
        JobMatch(job_id="b", title="B", score=0.5, body="body b"),
    ]
    fallback_out = rerank.rerank("Python CV", fallback_matches)
    assert [m.job_id for m in fallback_out] == ["a", "b"]


def test_rerank_local_missing_package_falls_back(monkeypatch, tmp_path):
    model_dir = tmp_path / "reranker"
    model_dir.mkdir()
    monkeypatch.setattr(rerank, "_LOCAL_MODEL", None)
    monkeypatch.setattr(rerank, "_LOCAL_MODEL_PATH", None)
    monkeypatch.setattr(
        rerank,
        "get_settings",
        lambda: Settings(reranker_provider="local", reranker_path=str(model_dir)),
    )
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("no sentence_transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    matches = [JobMatch(job_id="a", title="A", score=0.8, body="hello")]
    out = rerank.rerank("Python CV", matches)
    assert [m.job_id for m in out] == ["a"] and out[0].rerank_score is None


def test_reconcile_and_sort_verbatim_and_order():
    matches = [
        JobMatch(
            job_id="expired-job",
            title="Old Role",
            company="OldCo",
            score=0.95,
            deadline=date(2025, 1, 1),
            expired=True,
            body="Requires Python.",
        ),
        JobMatch(
            job_id="blocked-job",
            title="Senior Role",
            company="BigCo",
            score=0.90,
            deadline=date(2027, 5, 1),
            expired=False,
            body="Minimum 5+ years of backend engineering experience required. No visa sponsorship.",
        ),
        JobMatch(
            job_id="best-job",
            title="Grad ML",
            company="GoodCo",
            score=0.70,
            rerank_score=0.85,
            deadline=None,
            expired=False,
            body="Graduate role using Python and PyTorch. Visa sponsorship available.",
        ),
    ]
    explanations = [
        MatchExplanation(
            job_id="expired-job",
            fit_score=95,
            apply_verdict="Strong Apply",
            matched_skills=["Python"],
            missing_skills=[],
            reason="Great match but expired.",
            deadline="2099-01-01",
            expired=False,
        ),
        MatchExplanation(
            job_id="blocked-job",
            fit_score=65,
            apply_verdict="Skip",
            hard_blockers=[
                HardBlocker(requirement="5+ years experience", jd_quote="Minimum 5+ years of backend engineering experience"),
                HardBlocker(requirement="PhD hallucinated", jd_quote="PhD required in physics"),
            ],
            visa_sponsorship="no",
            visa_quote="No visa sponsorship.",
            matched_skills=["Python"],
            missing_skills=[],
            reason="Has experience blocker.",
        ),
        MatchExplanation(
            job_id="best-job",
            fit_score=88,
            apply_verdict="Strong Apply",
            visa_sponsorship="yes",
            visa_quote="this quote is not in the jd",
            matched_skills=["Python", "PyTorch"],
            ats_keyword_gaps=["Model Deployment"],
            missing_skills=[],
            reason="Strong graduate fit.",
        ),
        MatchExplanation(
            job_id="hallucinated-extra",
            fit_score=99,
            apply_verdict="Strong Apply",
            matched_skills=[],
            missing_skills=[],
            reason="Should be dropped.",
        ),
    ]
    sorted_m, sorted_e = llm.reconcile_and_sort(matches, explanations)
    assert [m.job_id for m in sorted_m] == ["best-job", "blocked-job", "expired-job"]
    assert [e.job_id for e in sorted_e] == ["best-job", "blocked-job", "expired-job"]

    # best-job visa_quote failed verbatim check -> downgraded to unknown
    assert sorted_e[0].visa_sponsorship == "unknown"
    assert sorted_e[0].visa_quote is None

    # blocked-job keeps verified blocker and drops hallucinated one, preserves valid visa quote
    assert len(sorted_e[1].hard_blockers) == 1
    assert sorted_e[1].hard_blockers[0].requirement == "5+ years experience"
    assert sorted_e[1].visa_sponsorship == "no"

    # expired-job deadline & expired overwritten deterministically from DB truth
    assert sorted_e[2].deadline == "2025-01-01"
    assert sorted_e[2].expired is True


def test_fake_explain_cpp_and_verdict():
    m = JobMatch(
        job_id="cpp-role",
        title="Systems Engineer",
        score=0.8,
        body="Looking for C++, C#, and Python engineers.",
    )
    out = llm.fake_explain("Experienced in C++, C#, Python, and Linux.", [m])
    assert set(out[0].matched_skills) == {"c++", "c#", "python"}
    assert out[0].apply_verdict == "Strong Apply"


def test_health_returns_503_when_db_down(monkeypatch):
    import psycopg
    from fastapi.testclient import TestClient

    from app import main as app_main

    def fail_connect(*_, **__):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(app_main, "ensure_schema", lambda: None)
    monkeypatch.setattr(app_main.psycopg, "connect", fail_connect)
    with TestClient(app_main.app) as c:
        res = c.get("/health")
    assert res.status_code == 503
    body = res.json()
    assert body["status"] == "degraded"
    assert body["db"] == "error"
    assert body["service"] == "jobfinding-rag-matcher"


def test_claude_hook_probe_health_states(monkeypatch):
    import importlib.util
    import io
    import json
    import urllib.error

    spec = importlib.util.spec_from_file_location("claude_hook", ROOT / "scripts/claude_hook.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)

    class _FakeResp:
        def __init__(self, status: int, body: dict):
            self.status = status
            self._raw = json.dumps(body).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # 1. ok + db ok -> "ok"
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *a, **kw: _FakeResp(200, {"service": "jobfinding-rag-matcher", "status": "ok", "db": "ok"}),
    )
    state, _ = hook.probe_health()
    assert state == "ok"

    # 2. 503 degraded from our service -> "db_down"
    def raise_503(*a, **kw):
        raise urllib.error.HTTPError(
            "http://localhost:8000/health",
            503,
            "Service Unavailable",
            None,
            io.BytesIO(json.dumps({"service": "jobfinding-rag-matcher", "status": "degraded", "db": "error"}).encode()),
        )

    monkeypatch.setattr(hook.urllib.request, "urlopen", raise_503)
    state, _ = hook.probe_health()
    assert state == "db_down"

    # 3. Foreign service occupying port 8000 -> "foreign" and ensure_up returns error
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *a, **kw: _FakeResp(200, {"status": "ok"}),
    )
    state, _ = hook.probe_health()
    assert state == "foreign"
    err = hook.ensure_up()
    assert err is not None and "another service" in err

    # 4. Connection refused -> "down"
    def raise_conn_err(*a, **kw):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(hook.urllib.request, "urlopen", raise_conn_err)
    state, _ = hook.probe_health()
    assert state == "down"
