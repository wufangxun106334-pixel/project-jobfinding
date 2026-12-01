CV = "Python PyTorch NLP LLM fine-tuning machine learning, built RAG with pgvector and FastAPI"


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_match_returns_unique_jobs(client):
    r = client.post("/match", json={"cv_text": CV, "k": 3})
    assert r.status_code == 200
    ids = [m["job_id"] for m in r.json()["matches"]]
    assert len(ids) == 3 and len(set(ids)) == 3


def test_match_validation(client):
    assert client.post("/match", json={"cv_text": "short", "k": 3}).status_code == 422


def test_explain_structured_output_and_tool(client):
    r = client.post("/match/explain", json={"cv_text": CV, "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert len(body["explanations"]) == 3
    for e in body["explanations"]:
        assert 0 <= e["fit_score"] <= 100
        assert isinstance(e["matched_skills"], list)


def test_get_deadline_flags_expired(seeded_db):
    from datetime import date

    from app.tools import get_deadline

    assert get_deadline("data-analyst-greenbank", today=date(2026, 12, 1))["expired"] is True
    assert get_deadline("devops-cloudco")["deadline"] is None
    assert "error" in get_deadline("nope")
