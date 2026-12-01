"""Retrieval: embed CV -> nearest chunks in pgvector -> aggregate per job."""
from app.db import connect
from app.embeddings import Embedder, get_embedder
from app.schemas import JobMatch

CANDIDATE_MULTIPLIER = 8  # fetch k*N chunks so one long JD can't fill the top-k


def search(cv_text: str, k: int = 5, embedder: Embedder | None = None,
           rerank: bool = False) -> list[JobMatch]:
    embedder = embedder or get_embedder()
    q = embedder.embed_query(cv_text)
    with connect() as conn:
        rows = conn.execute(
            """SELECT c.job_id, c.content, 1 - (c.embedding <=> %s::vector) AS sim,
                      j.title, j.company, j.url, j.deadline
               FROM chunks c JOIN jobs j ON j.id = c.job_id
               ORDER BY c.embedding <=> %s::vector
               LIMIT %s""",
            (str(q), str(q), k * CANDIDATE_MULTIPLIER),
        ).fetchall()

    jobs: dict[str, JobMatch] = {}
    for job_id, content, sim, title, company, url, deadline in rows:
        m = jobs.get(job_id)
        if m is None:
            jobs[job_id] = JobMatch(job_id=job_id, title=title, company=company, url=url,
                                    deadline=deadline, score=float(sim), evidence=[content])
        else:  # max-sim aggregation; keep up to 3 evidence chunks
            m.score = max(m.score, float(sim))
            if len(m.evidence) < 3:
                m.evidence.append(content)

    ranked = sorted(jobs.values(), key=lambda m: m.score, reverse=True)
    if rerank:
        from app.rerank import rerank as do_rerank
        ranked = do_rerank(cv_text, ranked)
    return ranked[:k]
