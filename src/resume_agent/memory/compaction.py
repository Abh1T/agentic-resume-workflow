"""Context window management via turn-based sliding window and rolling summarization."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from resume_agent.config.settings import ModelRouter, Settings, get_settings
from resume_agent.observability.logging import get_logger

logger = get_logger("memory.compaction")

SummarizerFn = Callable[[list[dict[str, Any]], str], Awaitable[str]]


class CompactionMetrics(BaseModel):
    """Telemetry snapshot emitted on each compaction evaluation."""

    total_turns_before: int = Field(ge=0)
    total_turns_after: int = Field(ge=0)
    estimated_tokens_before: int = Field(ge=0)
    estimated_tokens_after: int = Field(ge=0)
    tokens_before: int = Field(default=0, ge=0)
    tokens_after: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)
    max_tokens: int = Field(default=128_000, ge=1)
    utilization_before: float = Field(ge=0.0)
    utilization_after: float = Field(ge=0.0)
    utilization_ratio: float = Field(default=0.0, ge=0.0)
    compacted: bool = Field(default=False)
    summarized_turns: int = Field(default=0, ge=0)
    turns_summarized: int = Field(default=0, ge=0)
    kept_recent_turns: int = Field(default=0, ge=0)
    sliding_window_kept: int = Field(default=0, ge=0)
    threshold_ratio: float = Field(default=0.80, ge=0.0)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ContextCompactionManager:
    """Manages token budgets with a sliding window and SummaryAgent rolling compaction."""

    def __init__(
        self,
        settings: Settings | None = None,
        summarizer_fn: SummarizerFn | None = None,
    ) -> None:
        """Initializes the compaction manager.

        Args:
            settings: Application settings defining window size, max tokens, and threshold.
            summarizer_fn: Optional async callback `(older_turns, previous_summary) -> str`.
        """
        self._settings = settings or get_settings()
        self._summarizer_fn = summarizer_fn
        self._router = ModelRouter(self._settings)
        self.history: list[CompactionMetrics] = []

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Estimates token count across message dicts using ~4 chars per token heuristic.

        Args:
            messages: List of conversation turn dictionaries.

        Returns:
            Estimated integer token count.
        """
        if not messages:
            return 0
        total_chars = 0
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content") or msg.get("text") or ""
                if not isinstance(content, str):
                    content = json.dumps(content, default=str)
                role = str(msg.get("role", ""))
                total_chars += len(role) + len(content) + 16
            else:
                total_chars += len(str(msg)) + 16
        return max(1, total_chars // 4)

    def utilization_ratio(
        self,
        messages: list[dict[str, Any]],
        rolling_summary: str = "",
    ) -> float:
        """Computes current token utilization ratio against context_window_max_tokens.

        Args:
            messages: Active conversation turns.
            rolling_summary: Current rolling summary string.

        Returns:
            Ratio in `[0.0, ...)` representing fraction of max context window used.
        """
        max_tokens = max(1, self._settings.context_window_max_tokens)
        summary_tokens = len(rolling_summary) // 4 if rolling_summary else 0
        total_tokens = self.estimate_tokens(messages) + summary_tokens
        return round(total_tokens / max_tokens, 4)

    async def _default_summarize(
        self,
        older_turns: list[dict[str, Any]],
        previous_summary: str,
    ) -> str:
        """Summarizes older turns using Gemini Flash in live mode or extractive fallback."""
        formatted_turns = "\n".join(
            f"- [{t.get('role', 'user')}]: {str(t.get('content', ''))[:400]}"
            for t in older_turns
        )
        if self._settings.is_live_mode:
            try:
                from google import genai

                if self._settings.google_genai_use_vertexai:
                    client = genai.Client(
                        vertexai=True,
                        project=self._settings.google_cloud_project or None,
                        location=self._settings.google_cloud_location or "us-central1",
                    )
                else:
                    client = genai.Client(api_key=self._settings.google_api_key or None)
                prompt = (
                    "You are SummaryAgent. Condense the prior conversation turns and previous "
                    "rolling summary into a concise, factual working memory preserving target "
                    "role, company, candidate facts, ATS keywords, and pending decisions.\n\n"
                    f"Previous Summary:\n{previous_summary or '(none)'}\n\n"
                    f"Turns to Summarize:\n{formatted_turns}"
                )
                response = client.models.generate_content(
                    model=self._router.for_role("summary"),
                    contents=prompt,
                )
                if getattr(response, "text", None):
                    return response.text.strip()
            except Exception as exc:
                logger.warning("summary_agent_llm_fallback", reason=str(exc))

        # Deterministic extractive fallback for demo mode or offline tests
        snippets: list[str] = []
        if previous_summary.strip():
            snippets.append(previous_summary.strip())
        for turn in older_turns:
            role = str(turn.get("role", "user"))
            content = " ".join(str(turn.get("content", "")).split())
            if content:
                snippets.append(f"[{role}] {content[:180]}")
        combined = " | ".join(snippets)
        if len(combined) > 1600:
            combined = combined[-1600:]
        return f"Rolling Summary ({len(older_turns)} compacted turns): {combined}"

    async def compact_if_needed(
        self,
        messages: list[dict[str, Any]],
        rolling_summary: str = "",
        force: bool = False,
    ) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        """Compacts older turns outside the sliding window when threshold is reached.

        Args:
            messages: Ordered list of conversation message dictionaries.
            rolling_summary: Existing rolling summary text from prior compactions.
            force: If True, forces compaction whenever turns exceed sliding_window_turns.

        Returns:
            Tuple of `(compacted_messages, updated_rolling_summary, metrics_dict)`.
        """
        window = max(1, self._settings.sliding_window_turns)
        max_tokens = max(1, self._settings.context_window_max_tokens)
        tokens_before = self.estimate_tokens(messages) + (
            len(rolling_summary) // 4 if rolling_summary else 0
        )
        util_before = self.utilization_ratio(messages, rolling_summary)

        if len(messages) <= window or (
            not force and util_before < self._settings.compaction_threshold_ratio
        ):
            kept_count = len(messages)
            metrics = CompactionMetrics(
                total_turns_before=len(messages),
                total_turns_after=kept_count,
                estimated_tokens_before=tokens_before,
                estimated_tokens_after=tokens_before,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                tokens_used=tokens_before,
                max_tokens=max_tokens,
                utilization_before=util_before,
                utilization_after=util_before,
                utilization_ratio=util_before,
                compacted=False,
                summarized_turns=0,
                turns_summarized=0,
                kept_recent_turns=kept_count,
                sliding_window_kept=kept_count,
                threshold_ratio=self._settings.compaction_threshold_ratio,
            )
            return list(messages), rolling_summary, metrics.model_dump()

        older_turns = messages[:-window]
        recent_turns = list(messages[-window:])

        summarizer = self._summarizer_fn or self._default_summarize
        new_summary = await summarizer(older_turns, rolling_summary)

        tokens_after = self.estimate_tokens(recent_turns) + (
            len(new_summary) // 4 if new_summary else 0
        )
        util_after = self.utilization_ratio(recent_turns, new_summary)
        summarized_count = len(older_turns)
        kept_count = len(recent_turns)

        metrics = CompactionMetrics(
            total_turns_before=len(messages),
            total_turns_after=kept_count,
            estimated_tokens_before=tokens_before,
            estimated_tokens_after=tokens_after,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_used=tokens_after,
            max_tokens=max_tokens,
            utilization_before=util_before,
            utilization_after=util_after,
            utilization_ratio=util_before,
            compacted=True,
            summarized_turns=summarized_count,
            turns_summarized=summarized_count,
            kept_recent_turns=kept_count,
            sliding_window_kept=kept_count,
            threshold_ratio=self._settings.compaction_threshold_ratio,
        )
        self.history.append(metrics)
        logger.info("context_compaction", **metrics.model_dump())
        return recent_turns, new_summary, metrics.model_dump()
