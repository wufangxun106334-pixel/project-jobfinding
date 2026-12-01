from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings

_initialized: set[tuple[str, int]] = set()


def reset_schema_cache() -> None:
    """Clear the per-process schema initialization cache (used after reset_db)."""
    _initialized.clear()


def init_schema(conn: psycopg.Connection, dim: int) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id           TEXT PRIMARY KEY,
            title        TEXT NOT NULL,
            company      TEXT,
            url          TEXT,
            location     TEXT,
            deadline     DATE,
            source       TEXT,
            body         TEXT NOT NULL,
            status       TEXT NOT NULL DEFAULT 'new',
            content_hash TEXT,
            updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )"""
    )
    # Idempotent column upgrades for existing databases.
    conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'new'")
    conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS content_hash TEXT")
    conn.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()")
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
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_job_id_idx ON chunks (job_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs (status)")
    conn.execute("CREATE INDEX IF NOT EXISTS jobs_deadline_idx ON jobs (deadline)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
        "ON chunks USING hnsw (embedding vector_cosine_ops)"
    )
    conn.commit()


def ensure_schema() -> None:
    """Run init_schema once per (database_url, embedding_dim) on its own connection."""
    s = get_settings()
    key = (s.database_url, s.embedding_dim)
    if key in _initialized:
        return
    with psycopg.connect(s.database_url) as conn:
        init_schema(conn, s.embedding_dim)
    _initialized.add(key)


@contextmanager
def connect():
    """Open a DB connection with vector registered, preserving caller transaction semantics."""
    ensure_schema()
    s = get_settings()
    with psycopg.connect(s.database_url) as conn:
        register_vector(conn)
        yield conn
