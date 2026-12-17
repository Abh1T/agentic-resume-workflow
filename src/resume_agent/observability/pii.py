"""PII redaction utilities with regex scrubbing and optional Google Cloud DLP."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

from resume_agent.config.settings import Settings, get_settings

logger = logging.getLogger(__name__)

try:
    from google.api_core.exceptions import GoogleAPIError
    from google.auth.exceptions import GoogleAuthError

    _DLP_INIT_ERRORS: tuple[type[Exception], ...] = (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        GoogleAuthError,
    )
    _DLP_CALL_ERRORS: tuple[type[Exception], ...] = (
        OSError,
        RuntimeError,
        ValueError,
        AttributeError,
        TypeError,
        GoogleAuthError,
        GoogleAPIError,
    )
except ImportError:  # pragma: no cover
    _DLP_INIT_ERRORS = (ImportError, OSError, RuntimeError, ValueError)
    _DLP_CALL_ERRORS = (OSError, RuntimeError, ValueError, AttributeError, TypeError)

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
)
_SSN_RE = re.compile(
    r"\b\d{3}-\d{2}-\d{4}\b",
)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)",
)
_ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+(?:[A-Za-z0-9.'-]+\s+){1,4}"
    r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|Lane|Ln|Way|Court|Ct|"
    r"Place|Pl|Circle|Cir|Parkway|Pkwy|Terrace|Ter)\.?"
    r"(?:\s*(?:#|Apt|Suite|Ste|Unit)\s*[A-Za-z0-9-]+)?\b",
    re.IGNORECASE,
)
_SECRET_PATTERNS = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
)

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "api_key",
        "google_api_key",
        "secret",
        "client_secret",
        "token",
        "access_token",
        "refresh_token",
        "password",
        "authorization",
    }
)


class PIIRedactor:
    """Redacts sensitive PII and API credentials from text and structured payloads."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initializes the redactor with optional Google Cloud DLP support.

        Args:
            settings: Application settings controlling Cloud DLP integration.
        """
        self._settings = settings or get_settings()
        self._dlp_client: Any | None = None
        self._dlp_parent: str = ""
        if self._settings.enable_cloud_dlp and self._settings.google_cloud_project:
            self._init_dlp_client()

    def _init_dlp_client(self) -> None:
        """Lazily initializes Google Cloud DLP client if installed and configured."""
        try:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
            self._dlp_parent = f"projects/{self._settings.google_cloud_project}"
        except _DLP_INIT_ERRORS as exc:
            logger.warning(
                "Cloud DLP client initialization skipped (%s); using regex fallback.",
                type(exc).__name__,
            )
            self._dlp_client = None
            self._dlp_parent = ""

    def _redact_with_dlp(self, text: str) -> str | None:
        """Attempts de-identification via Google Cloud DLP, returning None on failure."""
        if not self._dlp_client or not self._dlp_parent or not text:
            return None
        try:
            info_types = [
                {"name": "EMAIL_ADDRESS"},
                {"name": "PHONE_NUMBER"},
                {"name": "US_SOCIAL_SECURITY_NUMBER"},
                {"name": "STREET_ADDRESS"},
            ]
            transformations = [
                {
                    "info_types": [{"name": "EMAIL_ADDRESS"}],
                    "primitive_transformation": {
                        "replace_config": {"new_value": {"string_value": "[REDACTED_EMAIL]"}}
                    },
                },
                {
                    "info_types": [{"name": "PHONE_NUMBER"}],
                    "primitive_transformation": {
                        "replace_config": {"new_value": {"string_value": "[REDACTED_PHONE]"}}
                    },
                },
                {
                    "info_types": [{"name": "US_SOCIAL_SECURITY_NUMBER"}],
                    "primitive_transformation": {
                        "replace_config": {"new_value": {"string_value": "[REDACTED_SSN]"}}
                    },
                },
                {
                    "info_types": [{"name": "STREET_ADDRESS"}],
                    "primitive_transformation": {
                        "replace_config": {"new_value": {"string_value": "[REDACTED_ADDRESS]"}}
                    },
                },
            ]
            response = self._dlp_client.deidentify_content(
                request={
                    "parent": self._dlp_parent,
                    "deidentify_config": {
                        "info_type_transformations": {"transformations": transformations}
                    },
                    "inspect_config": {"info_types": info_types},
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except _DLP_CALL_ERRORS as exc:
            logger.debug(
                "Cloud DLP deidentify failed (%s); falling back to regex.",
                type(exc).__name__,
            )
            return None

    def _redact_secrets(self, text: str) -> str:
        """Scrubs API keys, bearer tokens, and common secret formats."""
        result = text
        for pattern in _SECRET_PATTERNS:
            result = pattern.sub("[REDACTED_SECRET]", result)
        return result

    def _redact_regex_pii(self, text: str) -> str:
        """Scrubs emails, SSNs, phone numbers, and street addresses via regex."""
        result = self._redact_secrets(text)
        result = _SSN_RE.sub("[REDACTED_SSN]", result)
        result = _EMAIL_RE.sub("[REDACTED_EMAIL]", result)
        result = _PHONE_RE.sub("[REDACTED_PHONE]", result)
        result = _ADDRESS_RE.sub("[REDACTED_ADDRESS]", result)
        return result

    def redact_text(self, text: str) -> str:
        """Redacts PII and secrets from a text string.

        Uses Google Cloud DLP when enabled and available, always applying regex
        secret and PII scrubbing as a guarantee and clean fallback.

        Args:
            text: Input text that may contain PII or API tokens.

        Returns:
            Sanitized string with sensitive tokens replaced by placeholders.
        """
        if not text:
            return text
        dlp_result = self._redact_with_dlp(text)
        if dlp_result is not None:
            return self._redact_regex_pii(dlp_result)
        return self._redact_regex_pii(text)

    def _redact_value(self, value: Any, key_hint: str = "") -> Any:
        """Recursively redacts values within nested dicts and sequences."""
        normalized_key = key_hint.strip().lower()
        if normalized_key in _SENSITIVE_KEY_NAMES and isinstance(value, str) and value:
            if "[REDACTED_" in value:
                return value
            return "[REDACTED_SECRET]"

        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {k: self._redact_value(v, key_hint=str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [self._redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._redact_value(item) for item in value)
        return value

    def redact_dict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Recursively redacts PII and secrets across a dictionary payload.

        Args:
            payload: Arbitrary dictionary to sanitize without mutating the input.

        Returns:
            A deep-copied dictionary with all string values redacted.
        """
        if not isinstance(payload, dict):
            return {}
        return {k: self._redact_value(v, key_hint=str(k)) for k, v in payload.items()}


@lru_cache(maxsize=1)
def get_pii_redactor() -> PIIRedactor:
    """Returns a cached PIIRedactor instance configured from settings."""
    return PIIRedactor(get_settings())
