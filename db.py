"""SQLite schema, connection management, and parameterized queries."""

from __future__ import annotations

import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

VALID_PRODUCT_AREAS: tuple[str, ...] = ("Billing", "Bug", "Feature Request", "Account")
VALID_STATUSES: tuple[str, ...] = ("Open", "Closed")
VALID_PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High", "Urgent")
VALID_SENDER_TYPES: tuple[str, ...] = ("Customer", "Agent")
VALID_DOMAIN_FLAGS: tuple[str, ...] = ("ok", "disposable", "unknown")

BUSY_TIMEOUT_SECONDS = 30


def get_default_db_path() -> str:
    """Return the configured SQLite database file path."""
    return os.getenv("DATABASE_PATH", "triage.db")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection (commit on success, rollback on error, ALWAYS close)."""
    resolved_path = str(db_path) if db_path is not None else get_default_db_path()
    # A generous timeout makes a brief overlap wait instead of raising "database is locked".
    conn = sqlite3.connect(resolved_path, timeout=BUSY_TIMEOUT_SECONDS)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_SECONDS * 1000};")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Create database tables and indexes if they do not already exist."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject TEXT NOT NULL,
        customer_email TEXT NOT NULL,
        product_area TEXT NOT NULL CHECK (
            product_area IN ('Billing', 'Bug', 'Feature Request', 'Account')
        ),
        status TEXT NOT NULL DEFAULT 'Open' CHECK (status IN ('Open', 'Closed')),
        priority TEXT NOT NULL DEFAULT 'Medium' CHECK (
            priority IN ('Low', 'Medium', 'High', 'Urgent')
        ),
        ai_summary TEXT NOT NULL DEFAULT '',
        ai_reason TEXT NOT NULL DEFAULT '',
        priority_overridden INTEGER NOT NULL DEFAULT 0,
        override_reason TEXT NOT NULL DEFAULT '',
        synthesis_cost INTEGER NOT NULL DEFAULT 0,
        domain_flag TEXT NOT NULL DEFAULT 'unknown' CHECK (
            domain_flag IN ('ok', 'disposable', 'unknown')
        ),
        reply_count INTEGER NOT NULL DEFAULT 0,
        last_activity TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    -- Enforce at most one Open ticket for a given customer_email + subject pair.
    -- Closed tickets with the same email + subject are permitted as historical records.
    CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_open_ticket
    ON tickets (LOWER(customer_email), LOWER(TRIM(subject)))
    WHERE status = 'Open';

    CREATE TABLE IF NOT EXISTS replies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticket_id INTEGER NOT NULL,
        sender_type TEXT NOT NULL CHECK (sender_type IN ('Customer', 'Agent')),
        message TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (ticket_id) REFERENCES tickets (id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_replies_ticket_id
    ON replies (ticket_id, id);

    CREATE TABLE IF NOT EXISTS notifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticket_id INTEGER NOT NULL,
        ticket_subject TEXT NOT NULL,
        reply_snippet TEXT NOT NULL,
        priority TEXT NOT NULL,
        assigned_agent TEXT NOT NULL DEFAULT 'oncall-triage@company.local',
        created_at TEXT NOT NULL,
        FOREIGN KEY (ticket_id) REFERENCES tickets (id) ON DELETE CASCADE
    );
    """
    with get_connection(db_path) as conn:
        try:
            # WAL lets reads continue while a write happens (stored in the DB file).
            conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.Error:
            logger.warning("Could not enable WAL journal mode; continuing without it.")
        conn.executescript(schema_sql)
    logger.debug("Initialized SQLite schema at %s", db_path or get_default_db_path())


def has_open_ticket(
    customer_email: str,
    subject: str,
    exclude_ticket_id: int | None = None,
    db_path: str | Path | None = None,
) -> bool:
    """Return True if an Open ticket exists with the same email and subject."""
    with get_connection(db_path) as conn:
        if exclude_ticket_id is None:
            row = conn.execute(
                """
                SELECT 1
                FROM tickets
                WHERE status = 'Open'
                  AND LOWER(customer_email) = LOWER(?)
                  AND LOWER(TRIM(subject)) = LOWER(TRIM(?))
                LIMIT 1
                """,
                (customer_email, subject),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT 1
                FROM tickets
                WHERE status = 'Open'
                  AND LOWER(customer_email) = LOWER(?)
                  AND LOWER(TRIM(subject)) = LOWER(TRIM(?))
                  AND id != ?
                LIMIT 1
                """,
                (customer_email, subject, exclude_ticket_id),
            ).fetchone()
        return row is not None


def insert_ticket(
    subject: str,
    customer_email: str,
    product_area: str,
    domain_flag: str,
    now_iso: str,
    db_path: str | Path | None = None,
) -> int:
    """Insert a new Open ticket and return its generated primary key."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (
                subject,
                customer_email,
                product_area,
                status,
                priority,
                ai_summary,
                ai_reason,
                priority_overridden,
                override_reason,
                synthesis_cost,
                domain_flag,
                reply_count,
                last_activity,
                created_at
            )
            VALUES (?, ?, ?, 'Open', 'Medium', '', '', 0, '', 0, ?, 0, ?, ?)
            """,
            (subject.strip(), customer_email, product_area, domain_flag, now_iso, now_iso),
        )
        return int(cursor.lastrowid)


def get_ticket(
    ticket_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fetch a single ticket by ID, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?",
            (ticket_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def list_tickets(
    status: str | None = None,
    priority: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return tickets ordered by most recent activity, optionally filtered."""
    clauses: list[str] = []
    params: list[Any] = []
    if status and status != "All":
        clauses.append("status = ?")
        params.append(status)
    if priority and priority != "All":
        clauses.append("priority = ?")
        params.append(priority)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT *
        FROM tickets
        {where_sql}
        ORDER BY last_activity DESC, id DESC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def update_ticket_status(
    ticket_id: int,
    status: str,
    last_activity: str,
    db_path: str | Path | None = None,
) -> None:
    """Update a ticket's status and last_activity timestamp."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE tickets
            SET status = ?, last_activity = ?
            WHERE id = ?
            """,
            (status, last_activity, ticket_id),
        )


def update_ticket_on_reply(
    ticket_id: int,
    last_activity: str,
    new_status: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Increment reply_count, refresh last_activity, and optionally update status."""
    with get_connection(db_path) as conn:
        if new_status is not None:
            conn.execute(
                """
                UPDATE tickets
                SET reply_count = reply_count + 1,
                    last_activity = ?,
                    status = ?
                WHERE id = ?
                """,
                (last_activity, new_status, ticket_id),
            )
        else:
            conn.execute(
                """
                UPDATE tickets
                SET reply_count = reply_count + 1,
                    last_activity = ?
                WHERE id = ?
                """,
                (last_activity, ticket_id),
            )


def update_ticket_ai_triage(
    ticket_id: int,
    ai_summary: str,
    ai_reason: str,
    priority: str,
    tokens_delta: int,
    priority_overridden: bool,
    override_reason: str,
    db_path: str | Path | None = None,
) -> None:
    """Persist computed summary, priority, override metadata, and token cost."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE tickets
            SET ai_summary = ?,
                ai_reason = ?,
                priority = ?,
                priority_overridden = ?,
                override_reason = ?,
                synthesis_cost = synthesis_cost + ?
            WHERE id = ?
            """,
            (
                ai_summary,
                ai_reason,
                priority,
                1 if priority_overridden else 0,
                override_reason,
                max(0, int(tokens_delta)),
                ticket_id,
            ),
        )


def insert_reply(
    ticket_id: int,
    sender_type: str,
    message: str,
    created_at: str,
    db_path: str | Path | None = None,
) -> int:
    """Insert a reply row for a ticket and return its generated ID."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO replies (ticket_id, sender_type, message, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (ticket_id, sender_type, message.strip(), created_at),
        )
        return int(cursor.lastrowid)


def get_replies_for_ticket(
    ticket_id: int,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return all replies for a ticket in chronological order."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM replies
            WHERE ticket_id = ?
            ORDER BY id ASC
            """,
            (ticket_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def list_recent_replies(
    limit: int = 200,
    sender_type: str | None = None,
    ticket_id: int | None = None,
    search_query: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return replies joined with parent ticket metadata, ordered newest-first."""
    clauses: list[str] = []
    params: list[Any] = []
    if sender_type and sender_type != "All":
        clauses.append("r.sender_type = ?")
        params.append(sender_type)
    if ticket_id is not None:
        clauses.append("r.ticket_id = ?")
        params.append(int(ticket_id))
    if search_query and search_query.strip():
        escaped = (
            search_query.strip()
            .lower()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        like_pattern = f"%{escaped}%"
        clauses.append(
            "(LOWER(r.message) LIKE ? ESCAPE '\\' "
            "OR LOWER(t.subject) LIKE ? ESCAPE '\\' "
            "OR LOWER(t.customer_email) LIKE ? ESCAPE '\\')"
        )
        params.extend((like_pattern, like_pattern, like_pattern))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, int(limit)))
    query = f"""
        SELECT
            r.id AS reply_id,
            r.ticket_id,
            r.sender_type,
            r.message,
            r.created_at,
            t.subject AS ticket_subject,
            t.customer_email,
            t.product_area,
            t.status AS ticket_status,
            t.priority AS ticket_priority,
            t.priority_overridden
        FROM replies r
        INNER JOIN tickets t ON t.id = r.ticket_id
        {where_sql}
        ORDER BY r.id DESC
        LIMIT ?
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def get_ticket_reply_previews(
    db_path: str | Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Return latest reply metadata and actual reply counts keyed by ticket_id."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                r.ticket_id,
                r.id AS reply_id,
                r.sender_type,
                r.message,
                r.created_at,
                stats.actual_count
            FROM replies r
            INNER JOIN (
                SELECT
                    ticket_id,
                    MAX(id) AS max_reply_id,
                    COUNT(*) AS actual_count
                FROM replies
                GROUP BY ticket_id
            ) stats
                ON stats.ticket_id = r.ticket_id
               AND stats.max_reply_id = r.id
            """
        ).fetchall()
        return {int(row["ticket_id"]): dict(row) for row in rows}


def insert_notification(
    ticket_id: int,
    ticket_subject: str,
    reply_snippet: str,
    priority: str,
    assigned_agent: str,
    created_at: str,
    db_path: str | Path | None = None,
) -> int:
    """Persist a simulated agent notification alert."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO notifications (
                ticket_id,
                ticket_subject,
                reply_snippet,
                priority,
                assigned_agent,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ticket_id, ticket_subject, reply_snippet, priority, assigned_agent, created_at),
        )
        return int(cursor.lastrowid)


def list_notifications(
    limit: int = 100,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return recent simulated agent notifications newest-first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM notifications
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def get_metrics(db_path: str | Path | None = None) -> dict[str, Any]:
    """Compute aggregate ticket and token usage metrics for triage review."""
    with get_connection(db_path) as conn:
        totals_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_tickets,
                COALESCE(SUM(synthesis_cost), 0) AS total_tokens,
                COALESCE(AVG(synthesis_cost), 0.0) AS avg_tokens_per_ticket
            FROM tickets
            """
        ).fetchone()

        priority_rows = conn.execute(
            """
            SELECT priority, COUNT(*) AS count
            FROM tickets
            GROUP BY priority
            """
        ).fetchall()

        status_rows = conn.execute(
            """
            SELECT status, COUNT(*) AS count
            FROM tickets
            GROUP BY status
            """
        ).fetchall()

        reply_rows = conn.execute(
            """
            SELECT sender_type, COUNT(*) AS count
            FROM replies
            GROUP BY sender_type
            """
        ).fetchall()

    by_priority = {p: 0 for p in VALID_PRIORITIES}
    for row in priority_rows:
        by_priority[row["priority"]] = int(row["count"])

    by_status = {s: 0 for s in VALID_STATUSES}
    for row in status_rows:
        by_status[row["status"]] = int(row["count"])

    replies_by_sender = {sender: 0 for sender in VALID_SENDER_TYPES}
    for row in reply_rows:
        replies_by_sender[row["sender_type"]] = int(row["count"])
    total_replies = sum(replies_by_sender.values())

    return {
        "total_tickets": int(totals_row["total_tickets"]),
        "total_tokens": int(totals_row["total_tokens"]),
        "avg_tokens_per_ticket": float(totals_row["avg_tokens_per_ticket"]),
        "by_priority": by_priority,
        "by_status": by_status,
        "total_replies": total_replies,
        "replies_by_sender": replies_by_sender,
    }