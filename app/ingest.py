"""Load JD markdown files (YAML front-matter + body) -> chunk -> embed -> pgvector.

Usage: python -m app.ingest [data/jds]
"""
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.db import connect
from app.embeddings import Embedder, get_embedder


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


def parse_jd(path: Path) -> JobDoc:
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    if text.startswith("---"):
        _, fm, text = text.split("---", 2)
        meta = yaml.safe_load(fm) or {}
    return JobDoc(
        id=str(meta.get("id", path.stem)),
        title=meta.get("title", path.stem),
        company=meta.get("company"),
        url=meta.get("url"),
        location=meta.get("location"),
        deadline=meta.get("deadline"),
        source=meta.get("source"),
        body=text.strip(),
    )


def make_splitter() -> RecursiveCharacterTextSplitter:
    s = get_settings()
    # Split on markdown headings first so Responsibilities / Requirements stay together.
    return RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )


def chunk_job(job: JobDoc, splitter: RecursiveCharacterTextSplitter) -> list[str]:
    header = f"{job.title} at {job.company or 'unknown'}\n"
    return [header + c for c in splitter.split_text(job.body)]


def ingest(jobs: list[JobDoc], embedder: Embedder | None = None) -> int:
    embedder = embedder or get_embedder()
    splitter = make_splitter()
    n = 0
    with connect() as conn:
        for job in jobs:
            chunks = chunk_job(job, splitter)
            vectors = embedder.embed_documents(chunks)
            conn.execute(
                """INSERT INTO jobs (id, title, company, url, location, deadline, source, body)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (id) DO UPDATE SET title=EXCLUDED.title, company=EXCLUDED.company,
                     url=EXCLUDED.url, location=EXCLUDED.location, deadline=EXCLUDED.deadline,
                     source=EXCLUDED.source, body=EXCLUDED.body""",
                (job.id, job.title, job.company, job.url, job.location, job.deadline, job.source, job.body),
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
