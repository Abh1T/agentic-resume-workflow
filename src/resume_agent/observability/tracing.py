"""OpenTelemetry distributed tracing with in-memory span capture and W3C propagation."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Sequence
from typing import Any

from opentelemetry import propagate, trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from resume_agent.config.settings import get_settings
from resume_agent.observability.pii import get_pii_redactor

logger = logging.getLogger(__name__)

RECENT_SPANS: deque[dict[str, Any]] = deque(maxlen=200)
_SPAN_LOCK = threading.Lock()
_TRACING_CONFIGURED = False
_TRACER_PROVIDER: TracerProvider | None = None


class RecentSpanExporter(SpanExporter):
    """OpenTelemetry SpanExporter recording sanitized spans into an in-memory deque."""

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Exports finished spans into the in-memory ring buffer."""
        redactor = get_pii_redactor()
        entries: list[dict[str, Any]] = []
        for span in spans:
            ctx = span.context
            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            duration_ms = round(max(0, end_ns - start_ns) / 1_000_000, 3)
            raw_attrs = dict(span.attributes) if span.attributes else {}
            entries.append(
                {
                    "name": span.name,
                    "trace_id": format(ctx.trace_id, "032x") if ctx else "",
                    "span_id": format(ctx.span_id, "016x") if ctx else "",
                    "parent_span_id": (
                        format(span.parent.span_id, "016x") if span.parent else None
                    ),
                    "start_time_ns": start_ns,
                    "end_time_ns": end_ns,
                    "duration_ms": duration_ms,
                    "status": span.status.status_code.name if span.status else "UNSET",
                    "attributes": redactor.redact_dict(raw_attrs),
                }
            )
        with _SPAN_LOCK:
            RECENT_SPANS.extend(entries)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        """No-op shutdown for the in-memory exporter."""

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Immediately succeeds since spans are stored synchronously."""
        return True


def configure_tracing(force: bool = False) -> TracerProvider:
    """Configures OpenTelemetry TracerProvider, in-memory exporter, and optional OTLP/Cloud Trace.

    Args:
        force: If True, creates and installs a fresh TracerProvider.

    Returns:
        The configured OpenTelemetry TracerProvider.
    """
    global _TRACING_CONFIGURED, _TRACER_PROVIDER
    if _TRACING_CONFIGURED and _TRACER_PROVIDER is not None and not force:
        return _TRACER_PROVIDER

    settings = get_settings()
    resource = Resource.create({"service.name": settings.otel_service_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(RecentSpanExporter()))

    endpoint = settings.otel_exporter_otlp_endpoint.strip()
    project_id = settings.google_cloud_project.strip()
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            logger.warning("OTLP span exporter unavailable (%s); continuing locally.", exc)
    elif project_id:
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

            provider.add_span_processor(
                BatchSpanProcessor(CloudTraceSpanExporter(project_id=project_id))
            )
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            logger.warning("Cloud Trace span exporter unavailable (%s); continuing locally.", exc)

    trace.set_tracer_provider(provider)
    _TRACER_PROVIDER = provider
    _TRACING_CONFIGURED = True
    return provider


def get_tracer(name: str = "resume_agent") -> trace.Tracer:
    """Returns an OpenTelemetry tracer, initializing tracing if needed.

    Args:
        name: Instrumentation scope name.

    Returns:
        Configured OpenTelemetry Tracer.
    """
    if not _TRACING_CONFIGURED:
        configure_tracing()
    return trace.get_tracer(name)


def get_recent_spans(limit: int = 50) -> list[dict[str, Any]]:
    """Returns the most recent exported spans, newest first.

    Args:
        limit: Maximum number of spans to return.

    Returns:
        List of span dictionaries ordered from newest to oldest.
    """
    if limit <= 0:
        return []
    with _SPAN_LOCK:
        items = list(RECENT_SPANS)[-limit:]
    items.reverse()
    return items


def get_trace_headers() -> dict[str, str]:
    """Injects the current W3C trace context (`traceparent`, `tracestate`) into HTTP headers.

    Returns:
        Dictionary of propagation headers suitable for outgoing A2A HTTP requests.
    """
    headers: dict[str, str] = {}
    propagate.inject(headers)
    return headers


def extract_trace_context(headers: dict[str, Any]) -> Context:
    """Extracts W3C trace context from incoming HTTP request headers.

    Args:
        headers: Mapping of HTTP headers from an incoming request.

    Returns:
        OpenTelemetry Context carrying any extracted parent span context.
    """
    normalized = {str(k): str(v) for k, v in (headers or {}).items()}
    return propagate.extract(normalized)
