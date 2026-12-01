"""Load JD markdown files (YAML front-matter + body) -> chunk -> embed -> pgvector.

Usage: python -m app.ingest [data/jds]
"""
import hashlib
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.db import connect
from app.embeddings import Embedder, get_embedder

log = logging.getLogger(__name__)


@dataclass
class JobDoc:
    id: str
    title: str
    body: str
    company: str | None = None
    url: str | None = None
    location: str | None = None
    deadline: date | None = None
    source: str | None = None


def _clean_str(val: object) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _parse_deadline(val: object, path: Path) -> date | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return date.fromisoformat(s)
        except ValueError:
            log.warning("Invalid deadline %r in %s; treating as null", val, path)
            return None
    log.warning("Unsupported deadline type %r in %s; treating as null", type(val).__name__, path)
    return None


def parse_jd(path: Path) -> JobDoc:
    text = path.read_text(encoding="utf-8").lstrip("\ufeff")
    meta: dict = {}
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) < 3:
            raise ValueError(f"Malformed YAML front-matter in {path}: missing closing '---'")
        _, fm, text = parts
        loaded = yaml.safe_load(fm)
        if isinstance(loaded, dict):
            meta = loaded
    job_id = _clean_str(meta.get("id")) or path.stem
    title = _clean_str(meta.get("title")) or path.stem
    return JobDoc(
        id=job_id,
        title=title,
        company=_clean_str(meta.get("company")),
        url=_clean_str(meta.get("url")),
        location=_clean_str(meta.get("location")),
        deadline=_parse_deadline(meta.get("deadline"), path),
        source=_clean_str(meta.get("source")),
        body=text.strip(),
    )


def compute_content_hash(job: JobDoc) -> str:
    payload = f"{job.title}\n{job.company or ''}\n{job.body}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def make_splitter() -> RecursiveCharacterTextSplitter:
    s = get_settings()
    # Split on markdown headings first so Responsibilities / Requirements stay together.
    return RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )


def chunk_job(job: JobDoc, splitter: RecursiveCharacterTextSplitter) -> list[str]:
    if not job.body.strip():
        return []
    header = f"{job.title} at {job.company or 'unknown'}\n"
    return [header + c for c in splitter.split_text(job.body)]


def ingest(jobs: list[JobDoc], embedder: Embedder | None = None) -> int:
    seen_ids: set[str] = set()
    valid_jobs: list[JobDoc] = []
    for job in jobs:
        if not job.id.strip() or not job.title.strip():
            raise ValueError(f"Job missing required id/title: {job!r}")
        if job.id in seen_ids:
            raise ValueError(f"Duplicate job id in ingest batch: {job.id!r}")
        seen_ids.add(job.id)
        if not job.body.strip():
            log.warning("Skipping job %r (%s): empty body would create a 0-chunk ghost job", job.id, job.title)
            continue
        valid_jobs.append(job)

    if not valid_jobs:
        return 0

    embedder = embedder or get_embedder()
    splitter = make_splitter()
    n = 0
    with connect() as conn:
        existing_hashes = dict(conn.execute("SELECT id, content_hash FROM jobs").fetchall())
        for job in valid_jobs:
            content_hash = compute_content_hash(job)
            if existing_hashes.get(job.id) == content_hash:
                # Content unchanged: refresh mutable metadata only, skip paid embedding call.
                conn.execute(
                    """UPDATE jobs
                       SET url = %s, location = %s, deadline = %s, source = %s, updated_at = NOW()
                       WHERE id = %s""",
                    (job.url, job.location, job.deadline, job.source, job.id),
                )
                continue

            chunks = chunk_job(job, splitter)
            if not chunks:
                log.warning("Skipping job %r: text splitter returned 0 chunks", job.id)
                continue
            vectors = embedder.embed_documents(chunks)
            conn.execute(
                """INSERT INTO jobs (id, title, company, url, location, deadline, source, body, content_hash, updated_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,NOW())
                   ON CONFLICT (id) DO UPDATE SET
                     title=EXCLUDED.title,
                     company=EXCLUDED.company,
                     url=EXCLUDED.url,
                     location=EXCLUDED.location,
                     deadline=EXCLUDED.deadline,
                     source=EXCLUDED.source,
                     body=EXCLUDED.body,
                     content_hash=EXCLUDED.content_hash,
                     updated_at=NOW()""",
                (job.id, job.title, job.company, job.url, job.location, job.deadline, job.source, job.body, content_hash),
            )
            conn.execute("DELETE FROM chunks WHERE job_id = %s", (job.id,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (job_id, idx, content, embedding) VALUES (%s,%s,%s,%s::vector)",
                    [(job.id, i, c, str(v)) for i, (c, v) in enumerate(zip(chunks, vectors))],
                )
            n += len(chunks)
        conn.commit()
    return n


def load_dir(path: Path) -> list[JobDoc]:
    return [parse_jd(p) for p in sorted(path.glob("*.md"))]


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/jds")
    docs = load_dir(folder)
    print(f"Ingested {len(docs)} jobs, {ingest(docs)} chunks")
