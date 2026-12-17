"""Human-in-the-Loop (HITL) confirmation gate manager for high-stakes actions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from resume_agent.memory.session_store import PersistentSessionStore, get_session_store
from resume_agent.observability.logging import get_logger

logger = get_logger("plugins.hitl")

HIGH_STAKES_ACTIONS: frozenset[str] = frozenset(
    {
        "confirm_candidate_profile",
        "approve_resume_compilation",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class HITLManager:
    """Manages persistent human-in-the-loop confirmation gates."""

    def __init__(self, store: PersistentSessionStore | None = None) -> None:
        """Initializes HITLManager backed by PersistentSessionStore.

        Args:
            store: Optional session store instance (defaults to global store).
        """
        self._store = store or get_session_store()

    def create_gate(
        self,
        session_id: str,
        action: str,
        payload: dict[str, Any],
        summary: str = "",
    ) -> dict[str, Any]:
        """Creates and persists a pending HITL confirmation gate.

        Args:
            session_id: Active session ID.
            action: High-stakes action identifier (e.g., `confirm_candidate_profile`,
                `approve_resume_compilation`).
            payload: Structured data presented to the user for review/approval.
            summary: Human-readable prompt describing what is being confirmed.

        Returns:
            Persisted gate dictionary containing `gate_id`, `status="pending"`, etc.
        """
        gate_id = f"gate_{uuid.uuid4().hex[:12]}"
        gate = {
            "gate_id": gate_id,
            "session_id": session_id,
            "action": action,
            "status": "pending",
            "summary": summary or f"Human confirmation required for {action}.",
            "payload": dict(payload or {}),
            "feedback": None,
            "edits": {},
            "created_at": _utc_now_iso(),
            "resolved_at": None,
        }
        saved = self._store.save_hitl_gate(gate)
        logger.info(
            "hitl_gate_created",
            gate_id=gate_id,
            session_id=session_id,
            action=action,
            known_high_stakes=action in HIGH_STAKES_ACTIONS,
        )
        return saved

    def resolve_gate(
        self,
        gate_id: str,
        approved: bool,
        feedback: str | None = None,
        edits: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Resolves a pending HITL gate as approved or rejected.

        Args:
            gate_id: Identifier of the gate to resolve.
            approved: True to approve the action, False to reject/request changes.
            feedback: Optional human review comments or revision instructions.
            edits: Optional structured overrides supplied by the user.

        Returns:
            Updated gate dictionary, or None if the gate does not exist.
        """
        gate = self._store.get_hitl_gate(gate_id)
        if gate is None:
            return None

        gate["status"] = "approved" if approved else "rejected"
        gate["feedback"] = feedback
        gate["edits"] = dict(edits or {})
        gate["resolved_at"] = _utc_now_iso()
        saved = self._store.save_hitl_gate(gate)
        logger.info(
            "hitl_gate_resolved",
            gate_id=gate_id,
            session_id=gate["session_id"],
            action=gate["action"],
            status=gate["status"],
        )
        return saved

    def get_pending_gate(
        self,
        session_id: str,
        action: str | None = None,
    ) -> dict[str, Any] | None:
        """Returns the latest pending HITL gate for a session, optionally filtered by action."""
        return self._store.get_pending_hitl_gate(session_id=session_id, action=action)

    def get_gate(self, gate_id: str) -> dict[str, Any] | None:
        """Fetches a HITL gate by its ID."""
        return self._store.get_hitl_gate(gate_id)

    def list_gates(self, session_id: str) -> list[dict[str, Any]]:
        """Lists all HITL gates recorded for a session."""
        return self._store.list_hitl_gates(session_id)


@lru_cache(maxsize=1)
def get_hitl_manager() -> HITLManager:
    """Returns a cached HITLManager backed by the default PersistentSessionStore."""
    return HITLManager(store=get_session_store())
