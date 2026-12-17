"""Structured JSON logging with OpenTelemetry correlation and PII redaction."""

from __future__ import annotations

import logging
import sys
import threading
from collections import deque
from typing import Any

import structlog
from opentelemetry import trace

from resume_agent.config.settings import get_settings
from resume_agent.observability.pii import get_pii_redactor

RECENT_LOG_EVENTS: deque[dict[str, Any]] = deque(maxlen=200)
_LOG_LOCK = threading.Lock()
_LOGGING_CONFIGURED = False


def _add_service_name(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Injects the configured service name into every structured log event."""
    if "service" not in event_dict:
        event_dict["service"] = get_settings().otel_service_name
    return event_dict


def _add_otel_context(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Correlates structured logs with the active OpenTelemetry trace and span IDs."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is not None and ctx.is_valid:
        event_dict.setdefault("trace_id", format(ctx.trace_id, "032x"))
        event_dict.setdefault("span_id", format(ctx.span_id, "016x"))
    else:
        event_dict.setdefault("trace_id", "")
        event_dict.setdefault("span_id", "")
    return event_dict


def _redact_pii_processor(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Redacts PII and secrets from every log event before rendering or buffering."""
    return get_pii_redactor().redact_dict(event_dict)


def _json_safe(value: Any) -> Any:
    """Converts arbitrary objects into JSON-serializable representations."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _capture_recent_log_processor(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Stores a sanitized copy of each log event in the in-memory ring buffer."""
    sanitized = _json_safe(dict(event_dict))
    with _LOG_LOCK:
        RECENT_LOG_EVENTS.append(sanitized)
    return event_dict


def configure_logging(force: bool = False) -> None:
    """Configures structlog for structured JSON output with PII redaction.

    Args:
        force: If True, reconfigures logging even if already initialized.
    """
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED and not force:
        return

    settings = get_settings()
    level_name = settings.log_level.upper()
    numeric_level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=numeric_level,
        force=force,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
            _add_service_name,
            _add_otel_context,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            _redact_pii_processor,
            _capture_recent_log_processor,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )
    _LOGGING_CONFIGURED = True


def get_logger(name: str = "resume_agent") -> Any:
    """Returns a configured structlog logger bound with the given component name.

    Args:
        name: Logical logger/component name.

    Returns:
        A bound structlog logger emitting sanitized JSON events.
    """
    if not _LOGGING_CONFIGURED:
        configure_logging()
    return structlog.get_logger(name).bind(logger=name)


def get_recent_logs(limit: int = 50) -> list[dict[str, Any]]:
    """Returns the most recent sanitized log events, newest first.

    Args:
        limit: Maximum number of log events to return.

    Returns:
        List of structured log dictionaries ordered from newest to oldest.
    """
    if limit <= 0:
        return []
    with _LOG_LOCK:
        items = list(RECENT_LOG_EVENTS)[-limit:]
    items.reverse()
    return items
