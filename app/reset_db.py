"""Drop and recreate tables (needed after changing embedding model / dimension).
Usage: python -m app.reset_db"""
import psycopg

from app.config import get_settings
from app.db import init_schema, reset_schema_cache

if __name__ == "__main__":
    s = get_settings()
    with psycopg.connect(s.database_url) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, jobs CASCADE")
        reset_schema_cache()
        init_schema(conn, s.embedding_dim)
    print(f"reset done, vector({s.embedding_dim})")
