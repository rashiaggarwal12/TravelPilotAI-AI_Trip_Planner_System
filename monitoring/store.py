"""Persistence for trips, alerts, proposals and notifications.

Postgres when DATABASE_URL is set, else a local SQLite file (utils/db.py).
Each record is stored as its pydantic JSON plus the few columns that are
queried on.
"""

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from models.trip_ops import Alert, Notification, Proposal, Trip
from utils import db

DB_PATH = Path(__file__).resolve().parent / "ops.sqlite"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


@contextmanager
def get_connection():
    with db.connect(DB_PATH) as conn:
        yield conn


_initialized = set()


def init_db():
    # DDL once per database per process, not on every call.
    key = db.database_url() or str(DB_PATH)
    if key in _initialized:
        return
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS trips (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                start_date TEXT NOT NULL,
                data_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id TEXT PRIMARY KEY,
                trip_id TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                status TEXT NOT NULL,
                data_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_alerts_trip ON alerts(trip_id, status);
            CREATE TABLE IF NOT EXISTS proposals (
                id TEXT PRIMARY KEY,
                trip_id TEXT NOT NULL,
                alert_id TEXT NOT NULL,
                status TEXT NOT NULL,
                data_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_proposals_alert ON proposals(alert_id, status);
            CREATE TABLE IF NOT EXISTS notifications (
                id {serial_pk},
                trip_id TEXT,
                event TEXT NOT NULL,
                message TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)
    _initialized.add(key)


# -----------------------------
# Trips
# -----------------------------

def save_trip(trip: Trip) -> Trip:
    init_db()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO trips (id, status, start_date, data_json) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET status = excluded.status, start_date = excluded.start_date, "
            "data_json = excluded.data_json",
            (trip.id, trip.status, trip.start_date.isoformat(), trip.model_dump_json()),
        )
    return trip


def get_trip(trip_id: str) -> Optional[Trip]:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT data_json FROM trips WHERE id = ?", (trip_id,)).fetchone()
    return Trip.model_validate_json(row["data_json"]) if row else None


def list_trips(status: Optional[str] = None) -> List[Trip]:
    init_db()
    with get_connection() as conn:
        if status:
            rows = conn.execute(
                "SELECT data_json FROM trips WHERE status = ? ORDER BY start_date", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT data_json FROM trips ORDER BY start_date").fetchall()
    return [Trip.model_validate_json(r["data_json"]) for r in rows]


# -----------------------------
# Alerts
# -----------------------------

def save_alert(alert: Alert) -> Alert:
    init_db()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO alerts (id, trip_id, fingerprint, status, data_json) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET status = excluded.status, data_json = excluded.data_json",
            (alert.id, alert.trip_id, alert.fingerprint, alert.status, alert.model_dump_json()),
        )
    return alert


def get_alert(alert_id: str) -> Optional[Alert]:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT data_json FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    return Alert.model_validate_json(row["data_json"]) if row else None


def list_alerts(trip_id: Optional[str] = None, status: Optional[str] = None) -> List[Alert]:
    init_db()
    query, params = "SELECT data_json FROM alerts WHERE 1=1", []
    if trip_id:
        query += " AND trip_id = ?"
        params.append(trip_id)
    if status:
        query += " AND status = ?"
        params.append(status)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    alerts = [Alert.model_validate_json(r["data_json"]) for r in rows]
    return sorted(alerts, key=lambda a: a.created_at)


# -----------------------------
# Proposals
# -----------------------------

def save_proposal(proposal: Proposal) -> Proposal:
    init_db()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO proposals (id, trip_id, alert_id, status, data_json) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET status = excluded.status, data_json = excluded.data_json",
            (proposal.id, proposal.trip_id, proposal.alert_id, proposal.status, proposal.model_dump_json()),
        )
    return proposal


def get_proposal(proposal_id: str) -> Optional[Proposal]:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT data_json FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
    return Proposal.model_validate_json(row["data_json"]) if row else None


def list_proposals(
    trip_id: Optional[str] = None, alert_id: Optional[str] = None, status: Optional[str] = None
) -> List[Proposal]:
    init_db()
    query, params = "SELECT data_json FROM proposals WHERE 1=1", []
    for column, value in (("trip_id", trip_id), ("alert_id", alert_id), ("status", status)):
        if value:
            query += f" AND {column} = ?"
            params.append(value)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    proposals = [Proposal.model_validate_json(r["data_json"]) for r in rows]
    return sorted(proposals, key=lambda p: p.created_at)


# -----------------------------
# Notifications
# -----------------------------

def add_notification(event: str, message: str, trip_id: Optional[str] = None, payload: Optional[dict] = None) -> Notification:
    init_db()
    created_at = now_iso()
    payload = payload or {}
    with get_connection() as conn:
        notification_id = conn.execute(
            "INSERT INTO notifications (trip_id, event, message, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?) RETURNING id",
            (trip_id, event, message, json.dumps(payload, default=str), created_at),
        ).fetchone()["id"]
    return Notification(
        id=notification_id, trip_id=trip_id, event=event, message=message, payload=payload, created_at=created_at
    )


def list_notifications(trip_id: Optional[str] = None, limit: int = 50) -> List[Notification]:
    init_db()
    query, params = "SELECT * FROM notifications", []
    if trip_id:
        query += " WHERE trip_id = ?"
        params.append(trip_id)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [
        Notification(
            id=r["id"], trip_id=r["trip_id"], event=r["event"], message=r["message"],
            payload=json.loads(r["payload_json"]), created_at=r["created_at"],
        )
        for r in rows
    ]
