"""Persistent SQLite session store and ADK session service factory."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from resume_agent.config.settings import Settings, get_settings
from resume_agent.observability.logging import get_logger

logger = get_logger("memory.session_store")


def _utc_now_iso() -> str:
    """Returns current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def _resolve_sqlite_path(database_url: str) -> str:
    """Extracts a filesystem SQLite path (or ':memory:') from a SQLAlchemy URL."""
    url = (database_url or "").strip()
    if not url:
        return "./data/sessions.db"
    if ":///" in url:
        path = url.split(":///", 1)[1]
        return path or ":memory:"
    if url.startswith("sqlite:"):
        return url.split("sqlite:", 1)[1] or ":memory:"
    return "./data/sessions.db"


class PersistentSessionStore:
    """Resilient SQLite-backed store for sessions, turns, state, and HITL gates."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initializes the persistent session store and ensures schema tables exist.

        Args:
            db_path: Optional override path to the SQLite database file or ':memory:'.
            settings: Application settings used when db_path is not supplied.
        """
        self._settings = settings or get_settings()
        resolved = str(db_path) if db_path is not None else _resolve_sqlite_path(
            self._settings.database_url
        )
        self.db_path = resolved
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Creates SQLite tables and indexes if they do not exist."""
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    state_json TEXT NOT NULL DEFAULT '{}',
                    rolling_summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_turns_session_id ON turns(session_id, id)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_gates (
                    gate_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    feedback TEXT,
                    edits_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_hitl_session_status "
                "ON hitl_gates(session_id, status)"
            )
            self._conn.commit()

    def get_or_create_session(
        self,
        session_id: str,
        user_id: str = "default_user",
        initial_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Retrieves an existing session or creates a new one atomically."""
        now = _utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                return self._row_to_session(row)

            state_payload = initial_state or {}
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, state_json, rolling_summary, created_at, updated_at
                )
                VALUES (?, ?, ?, '', ?, ?)
                """,
                (session_id, user_id, json.dumps(state_payload), now, now),
            )
            self._conn.commit()
            return {
                "session_id": session_id,
                "user_id": user_id,
                "state": dict(state_payload),
                "rolling_summary": "",
                "created_at": now,
                "updated_at": now,
            }

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Returns the session record or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._row_to_session(row) if row is not None else None

    def _row_to_session(self, row: sqlite3.Row) -> dict[str, Any]:
        """Converts a SQLite row into a normalized session dictionary."""
        return {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "state": json.loads(row["state_json"] or "{}"),
            "rolling_summary": row["rolling_summary"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def update_state(
        self,
        session_id: str,
        updates: dict[str, Any],
        user_id: str = "default_user",
        rolling_summary: str | None = None,
    ) -> dict[str, Any]:
        """Merges key-value updates into the session's structured JSON state."""
        with self._lock:
            session = self.get_or_create_session(session_id, user_id=user_id)
            merged_state = dict(session["state"])
            merged_state.update(updates)
            new_summary = (
                rolling_summary if rolling_summary is not None else session["rolling_summary"]
            )
            now = _utc_now_iso()
            self._conn.execute(
                """
                UPDATE sessions
                SET state_json = ?, rolling_summary = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (json.dumps(merged_state), new_summary, now, session_id),
            )
            self._conn.commit()
            session["state"] = merged_state
            session["rolling_summary"] = new_summary
            session["updated_at"] = now
            return session

    def get_state(self, session_id: str) -> dict[str, Any]:
        """Returns the structured state dict for a session (empty dict if missing)."""
        session = self.get_session(session_id)
        return dict(session["state"]) if session else {}

    def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        user_id: str = "default_user",
    ) -> dict[str, Any]:
        """Appends a conversation turn to persistent history."""
        now = _utc_now_iso()
        with self._lock:
            self.get_or_create_session(session_id, user_id=user_id)
            cur = self._conn.execute(
                """
                INSERT INTO turns (session_id, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, json.dumps(metadata or {}), now),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            self._conn.commit()
            return {
                "id": cur.lastrowid,
                "session_id": session_id,
                "role": role,
                "content": content,
                "metadata": dict(metadata or {}),
                "created_at": now,
            }

    def get_turns(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Returns conversation turns for a session in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, session_id, role, content, metadata_json, created_at
                FROM turns
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "role": row["role"],
                    "content": row["content"],
                    "metadata": json.loads(row["metadata_json"] or "{}"),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def replace_turns(self, session_id: str, turns: list[dict[str, Any]]) -> None:
        """Replaces persisted turns for a session (used after context compaction)."""
        with self._lock:
            self._conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
            for turn in turns:
                self._conn.execute(
                    """
                    INSERT INTO turns (session_id, role, content, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        str(turn.get("role", "user")),
                        str(turn.get("content", "")),
                        json.dumps(turn.get("metadata", {})),
                        str(turn.get("created_at") or _utc_now_iso()),
                    ),
                )
            self._conn.commit()

    def save_hitl_gate(self, gate: dict[str, Any]) -> dict[str, Any]:
        """Persists or updates a human-in-the-loop confirmation gate."""
        with self._lock:
            self.get_or_create_session(gate["session_id"])
            self._conn.execute(
                """
                INSERT INTO hitl_gates (
                    gate_id, session_id, action, status, summary,
                    payload_json, feedback, edits_json, created_at, resolved_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(gate_id) DO UPDATE SET
                    status = excluded.status,
                    summary = excluded.summary,
                    payload_json = excluded.payload_json,
                    feedback = excluded.feedback,
                    edits_json = excluded.edits_json,
                    resolved_at = excluded.resolved_at
                """,
                (
                    gate["gate_id"],
                    gate["session_id"],
                    gate["action"],
                    gate["status"],
                    gate.get("summary", ""),
                    json.dumps(gate.get("payload", {})),
                    gate.get("feedback"),
                    json.dumps(gate.get("edits", {})),
                    gate.get("created_at") or _utc_now_iso(),
                    gate.get("resolved_at"),
                ),
            )
            self._conn.commit()
            return dict(gate)

    def get_hitl_gate(self, gate_id: str) -> dict[str, Any] | None:
        """Fetches a HITL gate by its ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM hitl_gates WHERE gate_id = ?",
                (gate_id,),
            ).fetchone()
            return self._row_to_gate(row) if row is not None else None

    def get_pending_hitl_gate(
        self,
        session_id: str,
        action: str | None = None,
    ) -> dict[str, Any] | None:
        """Returns the most recent pending HITL gate for a session."""
        with self._lock:
            if action:
                row = self._conn.execute(
                    """
                    SELECT * FROM hitl_gates
                    WHERE session_id = ? AND action = ? AND status = 'pending'
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (session_id, action),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT * FROM hitl_gates
                    WHERE session_id = ? AND status = 'pending'
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (session_id,),
                ).fetchone()
            return self._row_to_gate(row) if row is not None else None

    def list_hitl_gates(self, session_id: str) -> list[dict[str, Any]]:
        """Lists all HITL gates associated with a session."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM hitl_gates WHERE session_id = ? ORDER BY created_at DESC",
                (session_id,),
            ).fetchall()
            return [self._row_to_gate(row) for row in rows]

    def _row_to_gate(self, row: sqlite3.Row) -> dict[str, Any]:
        """Converts a SQLite row into a HITL gate dict."""
        return {
            "gate_id": row["gate_id"],
            "session_id": row["session_id"],
            "action": row["action"],
            "status": row["status"],
            "summary": row["summary"],
            "payload": json.loads(row["payload_json"] or "{}"),
            "feedback": row["feedback"],
            "edits": json.loads(row["edits_json"] or "{}"),
            "created_at": row["created_at"],
            "resolved_at": row["resolved_at"],
        }

    # Async convenience wrappers for async ADK / FastAPI / Flask async routes
    async def aget_or_create_session(
        self,
        session_id: str,
        user_id: str = "default_user",
        initial_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Async wrapper for get_or_create_session."""
        return await asyncio.to_thread(
            self.get_or_create_session, session_id, user_id, initial_state
        )

    async def aupdate_state(
        self,
        session_id: str,
        updates: dict[str, Any],
        user_id: str = "default_user",
        rolling_summary: str | None = None,
    ) -> dict[str, Any]:
        """Async wrapper for update_state."""
        return await asyncio.to_thread(
            self.update_state, session_id, updates, user_id, rolling_summary
        )

    async def aappend_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        user_id: str = "default_user",
    ) -> dict[str, Any]:
        """Async wrapper for append_turn."""
        return await asyncio.to_thread(
            self.append_turn, session_id, role, content, metadata, user_id
        )

    def close(self) -> None:
        """Closes the underlying SQLite connection."""
        with self._lock:
            self._conn.close()


@lru_cache(maxsize=1)
def get_session_store() -> PersistentSessionStore:
    """Returns a cached PersistentSessionStore backed by settings.database_url."""
    return PersistentSessionStore(settings=get_settings())


def build_adk_session_service(settings: Settings | None = None) -> Any:
    """Builds an ADK SessionService using DatabaseSessionService with safe fallback.

    Args:
        settings: Application settings containing database_url.

    Returns:
        An ADK BaseSessionService instance (DatabaseSessionService or InMemorySessionService).
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()
    try:
        from google.adk.sessions import DatabaseSessionService

        service = DatabaseSessionService(db_url=cfg.database_url)
    except (ImportError, OSError, RuntimeError, ValueError, SQLAlchemyError) as exc:
        from google.adk.sessions import InMemorySessionService

        logger.warning(
            "adk_session_service_fallback",
            backend="InMemorySessionService",
            reason=str(exc),
        )
        return InMemorySessionService()
    else:
        logger.info("adk_session_service_initialized", backend="DatabaseSessionService")
        return service
