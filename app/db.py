from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings


def init_schema(conn: psycopg.Connection, dim: int) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id        TEXT PRIMARY KEY,
            title     TEXT NOT NULL,
            company   TEXT,
            url       TEXT,
            location  TEXT,
            deadline  DATE,
            source    TEXT,
            body      TEXT NOT NULL
        )"""
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id        BIGSERIAL PRIMARY KEY,
            job_id    TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            idx       INT  NOT NULL,
            content   TEXT NOT NULL,
            embedding vector({dim}) NOT NULL
        )"""
    )
    current = conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()[0]
    if current != dim:
        raise RuntimeError(
            f"chunks.embedding is vector({current}) but EMBEDDING_DIM={dim}. "
            "Embedding model changed: run `python -m app.reset_db` and re-ingest."
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
        "ON chunks USING hnsw (embedding vector_cosine_ops)"
    )
    conn.commit()


@contextmanager
def connect():
    s = get_settings()
    with psycopg.connect(s.database_url) as conn:
        init_schema(conn, s.embedding_dim)
        yield conn
