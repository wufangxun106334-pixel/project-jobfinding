from pathlib import Path

from app.embeddings import FakeEmbedder
from app.ingest import ingest, load_dir
from app.match import search, update_job_status
from app.metrics import expired_leak_rate

ROOT = Path(__file__).resolve().parents[1]
CV = "Python PyTorch NLP LLM fine-tuning machine learning, built RAG with pgvector and FastAPI"


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert body["service"] == "jobfinding-rag-matcher"
    assert "reranker" in body


def test_match_returns_unique_jobs(client):
    r = client.post("/match", json={"cv_text": CV, "k": 3, "rerank": False})
    assert r.status_code == 200
    matches = r.json()["matches"]
    ids = [m["job_id"] for m in matches]
    assert len(ids) == 3 and len(set(ids)) == 3
    # Full JD body must be excluded from API JSON output
    assert all("body" not in m for m in matches)


def test_match_validation(client):
    assert client.post("/match", json={"cv_text": "short", "k": 3}).status_code == 422


def test_explain_structured_output_and_unified_sort(client):
    r = client.post("/match/explain", json={"cv_text": CV, "k": 3, "rerank": False})
    assert r.status_code == 200
    body = r.json()
    assert len(body["explanations"]) == 3
    assert [m["job_id"] for m in body["matches"]] == [e["job_id"] for e in body["explanations"]]
    for e in body["explanations"]:
        assert 0 <= e["fit_score"] <= 100
        assert e["apply_verdict"] in {"Strong Apply", "Tailor & Apply", "Stretch", "Skip"}
        assert isinstance(e["matched_skills"], list)


def test_include_expired_keeps_null_deadline_hides_expired(client):
    # Default include_expired=False must hide expired greenbank (2026-11-15) while keeping devops-cloudco (deadline=None)
    r = client.post("/match", json={"cv_text": CV, "k": 10, "rerank": False})
    assert r.status_code == 200
    matches = r.json()["matches"]
    ids = {m["job_id"] for m in matches}
    assert "data-analyst-greenbank" not in ids
    assert "devops-cloudco" in ids
    assert expired_leak_rate([m["expired"] for m in matches]) == 0.0


def test_status_lifecycle_and_exclude_statuses(client):
    res = client.patch("/jobs/ml-engineer-acme/status", json={"status": "applied"})
    assert res.status_code == 200 and res.json()["status"] == "applied"
    try:
        listed = client.get("/jobs", params={"status": "applied"}).json()
        assert any(j["job_id"] == "ml-engineer-acme" for j in listed)

        r = client.post("/match", json={"cv_text": CV, "k": 10, "rerank": False})
        ids = {m["job_id"] for m in r.json()["matches"]}
        assert "ml-engineer-acme" not in ids

        assert client.patch("/jobs/does-not-exist/status", json={"status": "skipped"}).status_code == 404
    finally:
        update_job_status("ml-engineer-acme", "new")


def test_ingest_content_hash_skips_reembedding(seeded_db):
    class CountingEmbedder(FakeEmbedder):
        def __init__(self):
            super().__init__(512)
            self.calls = 0

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            return super().embed_documents(texts)

    embedder = CountingEmbedder()
    chunks_reembedded = ingest(load_dir(ROOT / "data/jds"), embedder=embedder)
    assert chunks_reembedded == 0
    assert embedder.calls == 0


def test_fresh_session_ef_search_works(seeded_db):
    # seeded_db already ran ensure_schema(); search() opens a brand-new psycopg connection
    # without calling init_schema() in that session and executes set_config('hnsw.ef_search', ...).
    res = search(CV, k=10, rerank=False)
    assert len(res) == 8


def test_get_deadline_flags_expired(seeded_db):
    from datetime import date

    from app.tools import get_deadline

    assert get_deadline("data-analyst-greenbank", today=date(2026, 12, 1))["expired"] is True
    assert get_deadline("devops-cloudco")["deadline"] is None
    assert "error" in get_deadline("nope")
