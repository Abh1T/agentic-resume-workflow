"""Centralized configuration and strategic model routing."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API / Cloud Auth
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    google_genai_use_vertexai: bool = Field(default=False, alias="GOOGLE_GENAI_USE_VERTEXAI")
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field(default="us-central1", alias="GOOGLE_CLOUD_LOCATION")

    # Security & Cloud Integrations
    use_secret_manager: bool = Field(default=False, alias="USE_SECRET_MANAGER")
    enable_cloud_dlp: bool = Field(default=False, alias="ENABLE_CLOUD_DLP")

    # Strategic Model Routing (Pro for high-complexity reasoning, Flash for fast/cheap tasks)
    orchestrator_model: str = Field(default="gemini-2.5-pro", alias="ORCHESTRATOR_MODEL")
    latex_generator_model: str = Field(default="gemini-2.5-pro", alias="LATEX_GENERATOR_MODEL")
    research_model: str = Field(default="gemini-2.5-flash", alias="RESEARCH_MODEL")
    summary_model: str = Field(default="gemini-2.5-flash", alias="SUMMARY_MODEL")
    eval_model: str = Field(default="gemini-2.5-flash", alias="EVAL_MODEL")

    # Context Window & Compaction
    context_window_max_tokens: int = Field(default=128_000, alias="CONTEXT_WINDOW_MAX_TOKENS")
    compaction_threshold_ratio: float = Field(default=0.80, alias="COMPACTION_THRESHOLD_RATIO")
    sliding_window_turns: int = Field(default=6, alias="SLIDING_WINDOW_TURNS")

    # Persistent Storage
    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/sessions.db",
        alias="DATABASE_URL",
    )
    memory_db_path: str = Field(default="./data/memory.db", alias="MEMORY_DB_PATH")
    artifacts_dir: str = Field(default="./artifacts", alias="ARTIFACTS_DIR")

    # Network / Mesh
    flask_host: str = Field(default="127.0.0.1", alias="FLASK_HOST")
    flask_port: int = Field(default=8080, alias="FLASK_PORT")
    a2a_host: str = Field(default="127.0.0.1", alias="A2A_HOST")
    a2a_port: int = Field(default=8081, alias="A2A_PORT")
    a2a_base_url_override: str = Field(default="", alias="A2A_BASE_URL")
    service_role: Literal["all", "web", "a2a-mesh"] = Field(
        default="all",
        alias="SERVICE_ROLE",
    )

    # Observability
    otel_service_name: str = Field(default="agentic-resume-workflow", alias="OTEL_SERVICE_NAME")
    otel_exporter_otlp_endpoint: str = Field(default="", alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Execution mode: "auto" switches to live when a real GOOGLE_API_KEY is present
    agent_execution_mode: Literal["auto", "live", "demo"] = Field(
        default="auto",
        alias="AGENT_EXECUTION_MODE",
    )

    @property
    def a2a_base_url(self) -> str:
        """Base URL for the local or deployed A2A agent mesh."""
        override = self.a2a_base_url_override.strip()
        if override:
            return override.rstrip("/")
        return f"http://{self.a2a_host}:{self.a2a_port}"

    @property
    def has_valid_api_key(self) -> bool:
        """Returns True if a non-placeholder Gemini API key or Vertex AI config is set."""
        if self.google_genai_use_vertexai and self.google_cloud_project:
            return True
        key = self.google_api_key.strip()
        return bool(key) and not key.startswith("your-") and key != "placeholder"

    @property
    def is_live_mode(self) -> bool:
        """Determines whether LLM calls execute against live Gemini or deterministic demo mode."""
        if self.agent_execution_mode == "demo":
            return False
        if self.agent_execution_mode == "live":
            return True
        return self.has_valid_api_key

    def ensure_directories(self) -> None:
        """Ensures local data and artifact directories exist."""
        Path(self.memory_db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.artifacts_dir).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite"):
            db_path = self.database_url.split("///", 1)[-1]
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)


class ModelRouter:
    """Strategic model router selecting Pro vs. Flash based on task complexity."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def for_role(self, role: str) -> str:
        """Routes an agent role to the optimal Gemini model tier.

        High-complexity planning and LaTeX authoring route to Pro; fast extraction,
        web search, summarization, and self-evaluation route to Flash.
        """
        routing_table = {
            "orchestrator": self._settings.orchestrator_model,
            "latex_generator": self._settings.latex_generator_model,
            "job_research": self._settings.research_model,
            "pdf_parser": self._settings.research_model,
            "candidate_research": self._settings.research_model,
            "latex_compiler": self._settings.research_model,
            "summary": self._settings.summary_model,
            "self_eval": self._settings.eval_model,
        }
        return routing_table.get(role, self._settings.research_model)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns cached application settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings
