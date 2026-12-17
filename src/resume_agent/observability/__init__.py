"""Observability package: PII redaction, structured JSON logging, and OTel tracing."""

from resume_agent.observability.logging import (
    RECENT_LOG_EVENTS,
    configure_logging,
    get_logger,
    get_recent_logs,
)
from resume_agent.observability.pii import PIIRedactor, get_pii_redactor
from resume_agent.observability.tracing import (
    RECENT_SPANS,
    RecentSpanExporter,
    configure_tracing,
    extract_trace_context,
    get_recent_spans,
    get_trace_headers,
    get_tracer,
)

__all__ = [
    "RECENT_LOG_EVENTS",
    "RECENT_SPANS",
    "PIIRedactor",
    "RecentSpanExporter",
    "configure_logging",
    "configure_tracing",
    "extract_trace_context",
    "get_logger",
    "get_pii_redactor",
    "get_recent_logs",
    "get_recent_spans",
    "get_trace_headers",
    "get_tracer",
]
