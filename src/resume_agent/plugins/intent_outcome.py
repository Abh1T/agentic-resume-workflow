"""Intent vs. Outcome observability plugin for ADK agents and direct tool calls."""

from __future__ import annotations

import time
import uuid
from typing import Any

from resume_agent.observability.logging import get_logger
from resume_agent.observability.pii import get_pii_redactor

try:
    from google.adk.plugins.base_plugin import BasePlugin
except ImportError:  # pragma: no cover - fallback if ADK is not installed
    class BasePlugin:  # type: ignore[no-redef]
        def __init__(self, name: str) -> None:
            self.name = name


logger = get_logger("plugins.intent_outcome")


class IntentOutcomePlugin(BasePlugin):
    """Logs structured Intent and Outcome events with PII redaction and latency."""

    def __init__(self, name: str = "intent_outcome") -> None:
        """Initializes the plugin and correlation timer map."""
        super().__init__(name=name)
        self._timers: dict[str, float] = {}

    def _safe_payload(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        """Redacts PII/secrets from a dictionary payload before logging."""
        if not payload:
            return {}
        return get_pii_redactor().redact_dict(payload)

    def log_intent(
        self,
        kind: str,
        name: str,
        payload: dict[str, Any] | None = None,
        **extra: Any,
    ) -> str:
        """Logs a structured intent event (`tool_intent` or `agent_intent`).

        Args:
            kind: Entity category (`"tool"` or `"agent"`).
            name: Tool or agent name.
            payload: Input arguments or context parameters to sanitize and record.
            **extra: Additional structured metadata (e.g., `session_id`, `invocation_id`).

        Returns:
            A correlation token to pass to `log_outcome` for automatic latency tracking.
        """
        token = f"{kind}:{name}:{uuid.uuid4().hex[:12]}"
        self._timers[token] = time.perf_counter()
        event_name = f"{kind}_intent"
        logger.info(
            event_name,
            target_name=name,
            correlation_id=token,
            payload=self._safe_payload(payload),
            **self._safe_payload(extra),
        )
        return token

    def log_outcome(
        self,
        kind: str,
        name: str,
        status: str = "success",
        latency_ms: float | None = None,
        payload: dict[str, Any] | None = None,
        token: str | None = None,
        **extra: Any,
    ) -> None:
        """Logs a structured outcome event (`tool_outcome` or `agent_outcome`).

        Args:
            kind: Entity category (`"tool"` or `"agent"`).
            name: Tool or agent name.
            status: Outcome status (`"success"`, `"error"`, `"pending_confirmation"`, etc.).
            latency_ms: Explicit duration in milliseconds; computed from `token` if omitted.
            payload: Output or summary payload to sanitize and record.
            token: Correlation token previously returned by `log_intent`.
            **extra: Additional structured metadata.
        """
        computed_latency = latency_ms
        if computed_latency is None and token and token in self._timers:
            started = self._timers.pop(token)
            computed_latency = round((time.perf_counter() - started) * 1000.0, 2)
        elif token:
            self._timers.pop(token, None)

        event_name = f"{kind}_outcome"
        log_fn = logger.error if status == "error" else logger.info
        log_fn(
            event_name,
            target_name=name,
            status=status,
            latency_ms=computed_latency if computed_latency is not None else 0.0,
            correlation_id=token or "",
            payload=self._safe_payload(payload),
            **self._safe_payload(extra),
        )

    def _context_meta(self, ctx: Any) -> dict[str, Any]:
        """Extracts session/invocation identifiers from ADK CallbackContext or ToolContext."""
        meta: dict[str, Any] = {}
        if ctx is None:
            return meta
        for attr in ("invocation_id", "agent_name"):
            val = getattr(ctx, attr, None)
            if val:
                meta[attr] = str(val)
        session = getattr(ctx, "session", None)
        if session is not None:
            if getattr(session, "id", None):
                meta["session_id"] = str(session.id)
            if getattr(session, "user_id", None):
                meta["user_id"] = str(session.user_id)
        return meta

    async def before_agent_callback(
        self,
        *,
        agent: Any,
        callback_context: Any,
    ) -> Any:
        """ADK hook recording agent invocation intent."""
        agent_name = getattr(agent, "name", str(agent))
        meta = self._context_meta(callback_context)
        inv_id = meta.get("invocation_id", "")
        key = f"agent:{inv_id}:{agent_name}"
        self._timers[key] = time.perf_counter()
        logger.info("agent_intent", target_name=agent_name, **meta)
        return None

    async def after_agent_callback(
        self,
        *,
        agent: Any,
        callback_context: Any,
    ) -> Any:
        """ADK hook recording agent completion outcome and latency."""
        agent_name = getattr(agent, "name", str(agent))
        meta = self._context_meta(callback_context)
        inv_id = meta.get("invocation_id", "")
        key = f"agent:{inv_id}:{agent_name}"
        started = self._timers.pop(key, None)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2) if started else 0.0
        logger.info(
            "agent_outcome",
            target_name=agent_name,
            status="success",
            latency_ms=latency_ms,
            **meta,
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        """ADK hook recording tool invocation intent with redacted arguments."""
        tool_name = getattr(tool, "name", str(tool))
        meta = self._context_meta(tool_context)
        inv_id = meta.get("invocation_id", "")
        key = f"tool:{inv_id}:{tool_name}"
        self._timers[key] = time.perf_counter()
        logger.info(
            "tool_intent",
            target_name=tool_name,
            tool_args=self._safe_payload(tool_args),
            **meta,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """ADK hook recording tool completion outcome, status, and latency."""
        tool_name = getattr(tool, "name", str(tool))
        meta = self._context_meta(tool_context)
        inv_id = meta.get("invocation_id", "")
        key = f"tool:{inv_id}:{tool_name}"
        started = self._timers.pop(key, None)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2) if started else 0.0

        status = "success"
        if isinstance(result, dict) and result.get("status"):
            status = str(result["status"])

        log_fn = logger.error if status == "error" else logger.info
        log_fn(
            "tool_outcome",
            target_name=tool_name,
            status=status,
            latency_ms=latency_ms,
            result=self._safe_payload(result if isinstance(result, dict) else {"value": result}),
            **meta,
        )
        return None
