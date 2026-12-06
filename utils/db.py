"""One small database layer for SQLite and Postgres.

Runtime state (trips, alerts, proposals, notifications) uses Postgres when
DATABASE_URL is a postgres URL, and a local SQLite file otherwise, so the
app still runs with zero infrastructure. Callers write portable SQL:
`?` placeholders, `INSERT ... ON CONFLICT ... DO UPDATE`, `RETURNING`
(SQLite >= 3.35 has both), and the `{serial_pk}` token in DDL for an
auto-increment primary key.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

POSTGRES_PREFIXES = ("postgres://", "postgresql://")


def database_url() -> Optional[str]:
    url = os.getenv("DATABASE_URL", "").strip()
    return url if url.startswith(POSTGRES_PREFIXES) else None


def is_postgres() -> bool:
    return database_url() is not None


class Connection:
    """Thin wrapper giving both backends the same execute() and rows that
    support row["column"]."""

    def __init__(self, raw, postgres: bool):
        self.raw = raw
        self.postgres = postgres

    def _sql(self, sql: str) -> str:
        if self.postgres:
            return sql.replace("?", "%s").replace("{serial_pk}", "SERIAL PRIMARY KEY")
        return sql.replace("{serial_pk}", "INTEGER PRIMARY KEY AUTOINCREMENT")

    def execute(self, sql: str, params=()):
        return self.raw.execute(self._sql(sql), tuple(params))

    def executescript(self, script: str) -> None:
        for statement in (s.strip() for s in script.split(";")):
            if statement:
                self.execute(statement)


@contextmanager
def connect(sqlite_path: Path) -> Iterator[Connection]:
    """Commits on success, rolls back on error. sqlite_path is used only
    when no postgres DATABASE_URL is set."""
    url = database_url()
    if url:
        import psycopg
        from psycopg.rows import dict_row

        raw = psycopg.connect(url, row_factory=dict_row)
        postgres = True
    else:
        raw = sqlite3.connect(sqlite_path)
        raw.row_factory = sqlite3.Row
        postgres = False
    try:
        yield Connection(raw, postgres)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
