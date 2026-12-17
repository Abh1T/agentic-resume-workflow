"""Asynchronous long-term memory consolidation with SQLite FTS5 and Vertex hook."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from resume_agent.config.settings import Settings, get_settings
from resume_agent.observability.logging import get_logger
from resume_agent.observability.pii import get_pii_redactor

logger = get_logger("memory.async_memory")

_ROLE_HINT_RE = re.compile(
    r"\b(?:staff|senior|principal|lead|junior|software|ml|ai|backend|frontend|"
    r"full[- ]?stack|platform|data|cloud|devops|site reliability)\s+"
    r"(?:engineer|developer|scientist|architect|manager)\b",
    re.IGNORECASE,
)
_SKILL_HINTS = (
    "python",
    "typescript",
    "javascript",
    "go",
    "rust",
    "java",
    "c++",
    "kubernetes",
    "docker",
    "terraform",
    "gcp",
    "aws",
    "pytorch",
    "tensorflow",
    "langchain",
    "adk",
    "fastapi",
    "flask",
    "react",
    "sql",
    "postgresql",
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class AsyncMemoryConsolidator:
    """Non-blocking background consolidator persisting durable candidate memories."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initializes the SQLite memory store with FTS5 indexing when available.

        Args:
            db_path: Optional override path for memory.db or ':memory:'.
            settings: Application settings.
        """
        self._settings = settings or get_settings()
        self.db_path = str(db_path) if db_path is not None else self._settings.memory_db_path
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled = False
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._pending_threads: list[threading.Thread] = []
        self._init_schema()

    def _init_schema(self) -> None:
        """Creates the durable memory table and optional FTS5 index."""
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    facts_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id, created_at)"
            )
            try:
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        id UNINDEXED,
                        user_id UNINDEXED,
                        content,
                        facts_json
                    )
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            self._conn.commit()

    def _extract_durable_facts(
        self,
        turn_text: str,
        provided_facts: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Extracts durable preferences, target roles, and technical skills."""
        redactor = get_pii_redactor()
        facts = redactor.redact_dict(dict(provided_facts or {}))
        roles = sorted({m.group(0).strip() for m in _ROLE_HINT_RE.finditer(turn_text)})
        lower_text = turn_text.lower()
        skills = [skill for skill in _SKILL_HINTS if re.search(rf"\b{re.escape(skill)}\b", lower_text)]

        if roles:
            existing_roles = list(facts.get("target_roles", []))
            facts["target_roles"] = sorted(set(existing_roles + roles))
        if skills:
            existing_skills = list(facts.get("skills", []))
            facts["skills"] = sorted(set(existing_skills + skills))
        return facts

    def _sync_to_vertex_memory_bank(
        self,
        user_id: str,
        session_id: str,
        sanitized_text: str,
        facts: dict[str, Any],
    ) -> None:
        """Optional hook for forwarding consolidated memories to Vertex AI Memory Bank."""
        if not (self._settings.google_genai_use_vertexai and self._settings.google_cloud_project):
            return
        try:
            logger.debug(
                "vertex_memory_bank_hook",
                project=self._settings.google_cloud_project,
                user_id=user_id,
                session_id=session_id,
                fact_keys=list(facts.keys()),
            )
        except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("vertex_memory_bank_hook_skipped", reason=str(exc))

    def _consolidate_sync(
        self,
        session_id: str,
        user_id: str,
        turn_text: str,
        extracted_facts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """PII-redacts, extracts durable facts, and persists a memory record."""
        redactor = get_pii_redactor()
        sanitized_text = redactor.redact_text(turn_text or "").strip()
        facts = self._extract_durable_facts(sanitized_text, extracted_facts)
        category = str(facts.get("category", "career_context"))
        memory_id = str(uuid.uuid4())
        created_at = _utc_now_iso()
        facts_json = json.dumps(facts)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (id, user_id, session_id, category, content, facts_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (memory_id, user_id, session_id, category, sanitized_text, facts_json, created_at),
            )
            if self._fts_enabled:
                self._conn.execute(
                    "INSERT INTO memories_fts (id, user_id, content, facts_json) VALUES (?, ?, ?, ?)",
                    (memory_id, user_id, sanitized_text, facts_json),
                )
            self._conn.commit()

        self._sync_to_vertex_memory_bank(user_id, session_id, sanitized_text, facts)
        logger.info(
            "memory_consolidated",
            memory_id=memory_id,
            user_id=user_id,
            session_id=session_id,
            category=category,
        )
        return {
            "id": memory_id,
            "user_id": user_id,
            "session_id": session_id,
            "category": category,
            "content": sanitized_text,
            "facts": facts,
            "created_at": created_at,
        }

    async def _consolidate_async(
        self,
        session_id: str,
        user_id: str,
        turn_text: str,
        extracted_facts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Runs consolidation off the event loop thread."""
        return await asyncio.to_thread(
            self._consolidate_sync,
            session_id,
            user_id,
            turn_text,
            extracted_facts,
        )

    def schedule_consolidation(
        self,
        session_id: str,
        user_id: str,
        turn_text: str,
        extracted_facts: dict[str, Any] | None = None,
    ) -> asyncio.Task[Any] | threading.Thread:
        """Schedules non-blocking background memory consolidation.

        Uses `asyncio.create_task` when an event loop is running, or falls back to
        a background daemon thread in synchronous contexts.

        Args:
            session_id: Active session identifier.
            user_id: User identifier scoping long-term memory.
            turn_text: Conversation text to sanitize and extract facts from.
            extracted_facts: Optional pre-extracted structured facts.

        Returns:
            The scheduled `asyncio.Task` or `threading.Thread`.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            thread = threading.Thread(
                target=self._consolidate_sync,
                args=(session_id, user_id, turn_text, extracted_facts),
                daemon=True,
            )
            self._pending_threads.append(thread)
            thread.start()
            return thread
        else:
            task = loop.create_task(
                self._consolidate_async(session_id, user_id, turn_text, extracted_facts)
            )
            self._pending_tasks.add(task)
            task.add_done_callback(self._pending_tasks.discard)
            return task

    async def aflush(self) -> None:
        """Awaits any pending async consolidation tasks (helpful for graceful shutdown/tests)."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)
        self.flush_threads()

    def flush_threads(self, timeout: float = 5.0) -> None:
        """Joins any background consolidation threads."""
        for thread in list(self._pending_threads):
            if thread.is_alive():
                thread.join(timeout=timeout)
        self._pending_threads = [t for t in self._pending_threads if t.is_alive()]

    def recall(self, user_id: str, query: str = "", limit: int = 5) -> list[dict[str, Any]]:
        """Retrieves relevant durable memories for a user using FTS5 or LIKE search.

        Args:
            user_id: User identifier.
            query: Optional search query string.
            limit: Maximum number of memory records to return.

        Returns:
            List of memory dictionaries ordered by relevance/recency.
        """
        if limit <= 0:
            return []
        cleaned_query = (query or "").strip()

        with self._lock:
            rows: list[sqlite3.Row] = []
            if cleaned_query and self._fts_enabled:
                tokens = re.findall(r"[A-Za-z0-9_]+", cleaned_query)
                if tokens:
                    fts_expr = " OR ".join(f'"{tok}"*' for tok in tokens[:8])
                    try:
                        rows = self._conn.execute(
                            """
                            SELECT m.*
                            FROM memories_fts f
                            JOIN memories m ON m.id = f.id
                            WHERE f.user_id = ? AND memories_fts MATCH ?
                            ORDER BY bm25(memories_fts), m.created_at DESC
                            LIMIT ?
                            """,
                            (user_id, fts_expr, limit),
                        ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []

            if not rows and cleaned_query:
                like_pattern = f"%{cleaned_query}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE user_id = ? AND (content LIKE ? OR facts_json LIKE ?)
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (user_id, like_pattern, like_pattern, limit),
                ).fetchall()

            if not rows and not cleaned_query:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()

            return [
                {
                    "id": row["id"],
                    "user_id": row["user_id"],
                    "session_id": row["session_id"],
                    "category": row["category"],
                    "content": row["content"],
                    "facts": json.loads(row["facts_json"] or "{}"),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def close(self) -> None:
        """Closes the SQLite memory database connection."""
        with self._lock:
            self._conn.close()


@lru_cache(maxsize=1)
def get_memory_consolidator() -> AsyncMemoryConsolidator:
    """Returns a cached AsyncMemoryConsolidator instance."""
    return AsyncMemoryConsolidator(settings=get_settings())
