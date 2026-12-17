"""Secure secret management with Google Cloud Secret Manager and local .env fallback."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

from resume_agent.config.settings import Settings, get_settings

logger = logging.getLogger(__name__)

_SECRET_ID_MAP: dict[str, str] = {
    "GOOGLE_API_KEY": "google-api-key",
}

try:
    from google.api_core.exceptions import GoogleAPIError
    from google.auth.exceptions import GoogleAuthError

    _SECRET_INIT_ERRORS: tuple[type[Exception], ...] = (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        GoogleAuthError,
    )
    _SECRET_LOOKUP_ERRORS: tuple[type[Exception], ...] = (
        OSError,
        RuntimeError,
        ValueError,
        AttributeError,
        GoogleAPIError,
        GoogleAuthError,
    )
except ImportError:  # pragma: no cover
    _SECRET_INIT_ERRORS = (ImportError, OSError, RuntimeError, ValueError)
    _SECRET_LOOKUP_ERRORS = (OSError, RuntimeError, ValueError, AttributeError)


class SecretProvider:
    """Retrieves secrets from GCP Secret Manager in production or environment locally.

    Never hardcodes API keys or credentials. In cloud environments where
    ``USE_SECRET_MANAGER=TRUE`` and ``GOOGLE_CLOUD_PROJECT`` is set, secrets are
    fetched from Google Cloud Secret Manager using Application Default Credentials.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: Any | None = None

    def _get_gcp_client(self) -> Any:
        if self._client is None:
            from google.cloud import secretmanager  # type: ignore[import-not-found]

            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def _candidate_secret_ids(self, secret_name: str) -> list[str]:
        """Returns Secret Manager secret IDs to try (mapped kebab-case first, then raw)."""
        mapped = _SECRET_ID_MAP.get(secret_name)
        if mapped is None:
            mapped = secret_name.strip().lower().replace("_", "-")
        candidates: list[str] = []
        if mapped:
            candidates.append(mapped)
        if secret_name and secret_name not in candidates:
            candidates.append(secret_name)
        return candidates

    def get_secret(self, secret_name: str, default: str = "") -> str:
        """Fetches a secret value securely without logging its contents.

        Args:
            secret_name: Environment variable or Secret Manager secret ID.
            default: Fallback value if the secret is not configured.

        Returns:
            The resolved secret string.
        """
        if self._settings.use_secret_manager and self._settings.google_cloud_project:
            client: Any | None = None
            try:
                client = self._get_gcp_client()
            except _SECRET_INIT_ERRORS as exc:
                logger.warning(
                    "Secret Manager client unavailable (%s); falling back to environment.",
                    type(exc).__name__,
                )

            if client is not None:
                for secret_id in self._candidate_secret_ids(secret_name):
                    resource_name = (
                        f"projects/{self._settings.google_cloud_project}"
                        f"/secrets/{secret_id}/versions/latest"
                    )
                    try:
                        response = client.access_secret_version(request={"name": resource_name})
                        return response.payload.data.decode("utf-8").strip()
                    except _SECRET_LOOKUP_ERRORS as exc:
                        logger.debug(
                            "Secret Manager lookup failed for '%s' (%s).",
                            secret_id,
                            type(exc).__name__,
                        )

        return os.environ.get(secret_name, default).strip()

    def configure_runtime_credentials(self) -> None:
        """Injects resolved API keys into process environment and settings for ADK / google-genai."""
        api_key = self.get_secret("GOOGLE_API_KEY", default=self._settings.google_api_key)
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
            self._settings.google_api_key = api_key


@lru_cache(maxsize=1)
def get_secret_provider() -> SecretProvider:
    """Returns cached SecretProvider instance."""
    return SecretProvider()
