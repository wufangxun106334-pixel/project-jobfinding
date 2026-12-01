"""Tests run fully offline: fake embedder + fake LLM, real Postgres/pgvector.
Start the DB first:  docker compose up -d db"""
import os
from pathlib import Path

os.environ.setdefault("EMBEDDING_PROVIDER", "fake")
os.environ.setdefault("EMBEDDING_DIM", "512")
os.environ.setdefault("RERANKER_PROVIDER", "none")
os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/jobs_test")

import psycopg  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _db_available() -> bool:
    try:
        psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


@pytest.fixture(scope="session")
def seeded_db():
    if not _db_available():
        pytest.skip("Postgres not reachable; run `docker compose up -d db`")
    from app.db import connect
    from app.ingest import ingest, load_dir

    with connect() as conn:  # clean slate
        conn.execute("TRUNCATE jobs CASCADE")
        conn.commit()
    ingest(load_dir(ROOT / "data/jds"))
    yield


@pytest.fixture
def client(seeded_db):
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)
