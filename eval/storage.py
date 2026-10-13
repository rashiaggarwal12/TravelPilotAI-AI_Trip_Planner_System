"""Shared SQLite persistence for Phase 2 eval results — zero infra
(no Postgres/Docker needed), consistent with main.py's checkpointer
rationale. Swaps to Postgres in Phase 3.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).resolve().parent / "eval_results.sqlite"


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS eval_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                eval_type TEXT NOT NULL,
                run_at TEXT NOT NULL,
                summary_json TEXT NOT NULL
            )
        """)
        # response_json stores the full TravelResponse so the planning-error
        # rubric can be recalibrated later purely by re-reading stored
        # results — never needing to re-run the (expensive, rate-limited)
        # LLM calls again. See eval/architecture_eval.py's
        # compute_is_planning_error, which is evaluated fresh at
        # summarize()-time rather than being baked in here.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS architecture_eval_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                architecture TEXT NOT NULL,
                hard_failure INTEGER,
                response_json TEXT,
                completed_at TEXT,
                UNIQUE(query, architecture)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS groundedness_eval_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                destination TEXT NOT NULL,
                question TEXT NOT NULL,
                grounded_answer TEXT,
                ungrounded_answer TEXT,
                grounded_hallucination_rate REAL,
                ungrounded_hallucination_rate REAL,
                completed_at TEXT,
                UNIQUE(destination, question)
            )
        """)
        # Stores the full verification summary (per-round error counts and
        # violations) plus the final plan, so rubric changes can be
        # re-scored from disk without re-running the LLM.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS verification_eval_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                architecture TEXT NOT NULL,
                hard_failure INTEGER,
                verification_json TEXT,
                response_json TEXT,
                latency_s REAL,
                completed_at TEXT,
                UNIQUE(query, architecture)
            )
        """)


def save_eval_run(eval_type: str, summary: dict):
    init_db()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO eval_runs (eval_type, run_at, summary_json) VALUES (?, ?, ?)",
            (eval_type, datetime.now(timezone.utc).isoformat(), json.dumps(summary)),
        )


def get_latest_eval_run(eval_type: str) -> Optional[dict]:
    init_db()
    with get_connection() as conn:
        # Order by id, not run_at: two saves in quick succession can get
        # identical or out-of-order ISO timestamps (datetime.now() timestamp
        # precision + text comparison ties), which made this pick either
        # row nondeterministically. id is monotonically increasing.
        row = conn.execute(
            "SELECT * FROM eval_runs WHERE eval_type = ? ORDER BY id DESC LIMIT 1",
            (eval_type,),
        ).fetchone()

    if row is None:
        return None

    return {
        "eval_type": row["eval_type"],
        "run_at": row["run_at"],
        "summary": json.loads(row["summary_json"]),
    }


def get_all_eval_runs(eval_type: Optional[str] = None) -> list:
    init_db()
    with get_connection() as conn:
        if eval_type:
            rows = conn.execute(
                "SELECT * FROM eval_runs WHERE eval_type = ? ORDER BY id DESC",
                (eval_type,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM eval_runs ORDER BY id DESC").fetchall()

    return [
        {"eval_type": r["eval_type"], "run_at": r["run_at"], "summary": json.loads(r["summary_json"])}
        for r in rows
    ]


def ensure_architecture_items(queries: list, architectures=("single", "multi")):
    init_db()
    with get_connection() as conn:
        for query in queries:
            for arch in architectures:
                conn.execute(
                    "INSERT OR IGNORE INTO architecture_eval_items (query, architecture) VALUES (?, ?)",
                    (query, arch),
                )


def get_pending_architecture_items() -> list:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM architecture_eval_items WHERE completed_at IS NULL"
        ).fetchall()
    return [dict(r) for r in rows]


def save_architecture_item_result(query: str, architecture: str, result: dict):
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE architecture_eval_items
            SET hard_failure = ?, response_json = ?, completed_at = ?
            WHERE query = ? AND architecture = ?
            """,
            (
                int(result["hard_failure"]),
                result.get("response_json"),
                datetime.now(timezone.utc).isoformat(),
                query,
                architecture,
            ),
        )


def get_all_architecture_items() -> list:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM architecture_eval_items").fetchall()
    return [dict(r) for r in rows]


def ensure_groundedness_items(queries: list):
    init_db()
    with get_connection() as conn:
        for item in queries:
            conn.execute(
                "INSERT OR IGNORE INTO groundedness_eval_items (destination, question) VALUES (?, ?)",
                (item["destination"], item["question"]),
            )


def get_pending_groundedness_items() -> list:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM groundedness_eval_items WHERE completed_at IS NULL"
        ).fetchall()
    return [dict(r) for r in rows]


def save_groundedness_item_result(destination: str, question: str, result: dict):
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE groundedness_eval_items
            SET grounded_answer = ?, ungrounded_answer = ?,
                grounded_hallucination_rate = ?, ungrounded_hallucination_rate = ?,
                completed_at = ?
            WHERE destination = ? AND question = ?
            """,
            (
                result["grounded_answer"],
                result["ungrounded_answer"],
                result["grounded_hallucination_rate"],
                result["ungrounded_hallucination_rate"],
                datetime.now(timezone.utc).isoformat(),
                destination,
                question,
            ),
        )


def get_all_groundedness_items() -> list:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM groundedness_eval_items").fetchall()
    return [dict(r) for r in rows]


def ensure_verification_items(queries: list, architectures=("multi",)):
    init_db()
    with get_connection() as conn:
        for query in queries:
            for arch in architectures:
                conn.execute(
                    "INSERT OR IGNORE INTO verification_eval_items (query, architecture) VALUES (?, ?)",
                    (query, arch),
                )


def get_pending_verification_items() -> list:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM verification_eval_items WHERE completed_at IS NULL"
        ).fetchall()
    return [dict(r) for r in rows]


def save_verification_item_result(query: str, architecture: str, result: dict):
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE verification_eval_items
            SET hard_failure = ?, verification_json = ?, response_json = ?,
                latency_s = ?, completed_at = ?
            WHERE query = ? AND architecture = ?
            """,
            (
                int(result["hard_failure"]),
                result.get("verification_json"),
                result.get("response_json"),
                result.get("latency_s"),
                datetime.now(timezone.utc).isoformat(),
                query,
                architecture,
            ),
        )


def get_all_verification_items() -> list:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM verification_eval_items").fetchall()
    return [dict(r) for r in rows]
