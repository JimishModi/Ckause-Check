"""Database connection helper and SQL migration runner.

Run migrations:
    python -m src.db migrate
Verify extension + tables:
    python -m src.db check
"""

from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Iterator

import psycopg

from src.config import ROOT_DIR, settings

MIGRATIONS_DIR = ROOT_DIR / "migrations"


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    with psycopg.connect(settings.database_url) as conn:
        yield conn


def run_migrations() -> None:
    sql_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not sql_files:
        print("No migration files found.")
        return

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename   TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute("SELECT filename FROM schema_migrations")
            applied = {row[0] for row in cur.fetchall()}

            for path in sql_files:
                if path.name in applied:
                    print(f"skip  {path.name} (already applied)")
                    continue
                print(f"apply {path.name}")
                cur.execute(path.read_text(encoding="utf-8"))
                cur.execute(
                    "INSERT INTO schema_migrations (filename) VALUES (%s)",
                    (path.name,),
                )
        conn.commit()
    print("Migrations complete.")


def check_db() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version()")
            print("postgres:", cur.fetchone()[0])
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            row = cur.fetchone()
            print("pgvector:", row[0] if row else "NOT INSTALLED")
            cur.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                ORDER BY tablename
                """
            )
            tables = [r[0] for r in cur.fetchall()]
            print("tables:  ", ", ".join(tables))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "migrate":
        run_migrations()
    elif cmd == "check":
        check_db()
    else:
        print(f"Unknown command: {cmd}. Use 'migrate' or 'check'.")
        sys.exit(1)
