from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import psycopg

from app import llm
from app.config import get_settings
from app.db import ensure_schema
from app.match import list_jobs, search, update_job_status
from app.schemas import (
    ExplainResponse,
    JobStatusUpdate,
    JobSummary,
    MatchRequest,
    MatchResponse,
)

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        ensure_schema()
    except Exception as exc:  # allow app startup even if DB boots slightly later
        log.warning("Deferred schema init at startup: %s", exc)
    yield


app = FastAPI(title="JobFinding RAG Matcher", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health():
    s = get_settings()
    payload = {
        "service": "jobfinding-rag-matcher",
        "embedding": s.embedding_provider,
        "reranker": s.reranker_provider,
        "llm": s.llm_provider,
    }
    try:
        with psycopg.connect(s.database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:
        err_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "db": "error", "db_error": err_line, **payload},
        )
    return {"status": "ok", "db": "ok", **payload}


@app.get("/jobs", response_model=list[JobSummary])
def jobs(status: str | None = None) -> list[JobSummary]:
    return list_jobs(status=status)


@app.patch("/jobs/{job_id}/status")
def set_job_status(job_id: str, req: JobStatusUpdate) -> dict:
    if not update_job_status(job_id, req.status):
        raise HTTPException(status_code=404, detail=f"job not found: {job_id}")
    return {"job_id": job_id, "status": req.status}


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest) -> MatchResponse:
    matches = search(
        req.cv_text,
        req.k,
        rerank=req.rerank,
        include_expired=req.include_expired,
        exclude_statuses=list(req.exclude_statuses),
        location=req.location,
        job_ids=req.job_ids,
    )
    return MatchResponse(matches=matches)


@app.post("/match/explain", response_model=ExplainResponse)
def match_explain(req: MatchRequest) -> ExplainResponse:
    matches = search(
        req.cv_text,
        req.k,
        rerank=req.rerank,
        include_expired=req.include_expired,
        exclude_statuses=list(req.exclude_statuses),
        location=req.location,
        job_ids=req.job_ids,
    )
    try:
        explanations = llm.explain(req.cv_text, matches)
    except llm.LLMRefusal as e:
        raise HTTPException(status_code=422, detail=f"model refused: {e}")
    matches, explanations = llm.reconcile_and_sort(matches, explanations)
    return ExplainResponse(
        matches=matches,
        explanations=explanations,
        provider=get_settings().llm_provider,
    )
