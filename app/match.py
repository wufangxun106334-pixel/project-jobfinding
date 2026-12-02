"""Retrieval: embed CV -> nearest chunks in pgvector -> aggregate per job -> optional rerank."""
from datetime import date

from app.config import get_settings
from app.db import connect
from app.embeddings import Embedder, get_embedder
from app.schemas import JobMatch, JobSummary

CANDIDATE_MULTIPLIER = 8  # fetch k*N chunks so one long JD can't fill the top-k


def search(
    cv_text: str,
    k: int = 5,
    embedder: Embedder | None = None,
    rerank: bool = False,
    *,
    include_expired: bool = True,
    exclude_statuses: list[str] | None = None,
    location: str | None = None,
    today: date | None = None,
    job_ids: list[str] | None = None,
) -> list[JobMatch]:
    s = get_settings()
    embedder = embedder or get_embedder()
    q = embedder.embed_query(cv_text)
    limit = k * CANDIDATE_MULTIPLIER
    ef_search = max(s.hnsw_ef_search, limit)
    effective_today = today or date.today()

    where_clauses: list[str] = []
    where_params: list = []
    if not include_expired:
        where_clauses.append("(j.deadline IS NULL OR j.deadline >= %s)")
        where_params.append(effective_today)
    if exclude_statuses:
        where_clauses.append("NOT (j.status = ANY(%s))")
        where_params.append(list(exclude_statuses))
    if location and location.strip():
        where_clauses.append("j.location ILIKE %s")
        where_params.append(f"%{location.strip()}%")

    if job_ids:
        where_clauses.append("j.id = ANY(%s)")
        where_params.append(list(job_ids))

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    sql = f"""
        SELECT c.job_id, c.content, 1 - (c.embedding <=> %s::vector) AS sim,
               j.title, j.company, j.url, j.location, j.deadline, j.status, j.body
        FROM chunks c JOIN jobs j ON j.id = c.job_id
        {where_sql}
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
    """
    params = [str(q), *where_params, str(q), limit]

    with connect() as conn:
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(ef_search),))
        rows = conn.execute(sql, params).fetchall()

    jobs: dict[str, JobMatch] = {}
    for job_id, content, sim, title, company, url, loc, deadline, status, body in rows:
        m = jobs.get(job_id)
        is_expired = bool(deadline is not None and deadline < effective_today)
        if m is None:
            jobs[job_id] = JobMatch(
                job_id=job_id,
                title=title,
                company=company,
                url=url,
                location=loc,
                deadline=deadline,
                status=status,
                score=float(sim),
                expired=is_expired,
                evidence=[content],
                body=body,
            )
        else:  # max-sim aggregation; keep up to 3 evidence chunks
            m.score = max(m.score, float(sim))
            if len(m.evidence) < 3:
                m.evidence.append(content)

    ranked = sorted(jobs.values(), key=lambda m: m.score, reverse=True)
    if rerank:
        from app.rerank import rerank as do_rerank

        pool_size = max(k * 2, 10)
        ranked = do_rerank(cv_text, ranked[:pool_size])
    return ranked[:k]


def update_job_status(job_id: str, status: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE jobs SET status = %s, updated_at = NOW() WHERE id = %s",
            (status, job_id),
        )
        conn.commit()
        return cur.rowcount > 0


def list_jobs(status: str | None = None, today: date | None = None) -> list[JobSummary]:
    effective_today = today or date.today()
    sql = "SELECT id, title, company, location, deadline, status, url FROM jobs"
    params: list = []
    if status:
        sql += " WHERE status = %s"
        params.append(status)
    sql += " ORDER BY updated_at DESC, id ASC"

    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        JobSummary(
            job_id=job_id,
            title=title,
            company=company,
            location=loc,
            deadline=deadline,
            status=st,
            url=url,
            expired=bool(deadline is not None and deadline < effective_today),
        )
        for job_id, title, company, loc, deadline, st, url in rows
    ]
