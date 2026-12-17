"""Context Compaction Summary ADK agent and async turn-summarization helper."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from resume_agent.config.settings import ModelRouter, get_settings
from resume_agent.observability.logging import get_logger

logger = get_logger("agents.summary_agent")

AGENT_NAME = "context_summary_agent"

_INSTRUCTION = """You are the Context Compaction & Memory Summarizer Agent.

CONSTITUTION & OPERATING RULES:
1. Condense older conversation turns into a crisp, high-signal working summary
   so the orchestrator stays well under the context window limit.
2. Preserve ALL critical state verbatim:
   - Candidate name, verified contact details, and human-confirmed profile edits
   - Target job title, company, and prioritized ATS keywords
   - Uploaded PDF paths, discovered gaps, and generated artifact IDs / PDF paths
   - Pending human-in-the-loop (HITL) confirmations or unresolved errors
3. Omit verbose tool chatter, duplicate phrasing, and raw LaTeX preambles.
4. Keep output under 400 words using clear bulleted sections.
"""


def build_summary_agent() -> LlmAgent:
    """Builds the Flash-tier ADK LlmAgent for context compaction."""
    settings = get_settings()
    model_name = ModelRouter(settings).for_role("summary")
    return LlmAgent(
        name=AGENT_NAME,
        model=model_name,
        description="Compacts older conversation turns into a structured working memory summary.",
        instruction=_INSTRUCTION,
    )


def _deterministic_compact_summary(turns: list[dict[str, Any]], previous_summary: str = "") -> str:
    """Builds a deterministic structured summary when running in demo/offline mode."""
    lines: list[str] = ["[Compacted Context Summary]"]
    if previous_summary.strip():
        lines.append(f"Prior Summary: {previous_summary.strip()[:600]}")

    highlights: list[str] = []
    for idx, turn in enumerate(turns, start=1):
        role = str(turn.get("role", "unknown")).upper()
        content = str(turn.get("content") or turn.get("text") or "").strip()
        if not content:
            continue
        snippet = " ".join(content.split())[:220]
        highlights.append(f"- Turn {idx} ({role}): {snippet}")

    if highlights:
        lines.append("Recent Compacted Turns:")
        lines.extend(highlights[-12:])
    return "\n".join(lines)


async def summarize_turns(turns: list[dict[str, Any]], previous_summary: str = "") -> str:
    """Compacts conversation turns into a concise context summary at >=80% capacity.

    In live mode, executes `context_summary_agent` via an ephemeral ADK Runner
    to synthesize a structured summary preserving candidate details, target job
    criteria, artifact IDs, and pending approvals. In demo mode (or on live
    failure), produces a deterministic structured compaction summary.

    Args:
        turns: Ordered list of conversation turn dictionaries (e.g., `role`, `content`).
        previous_summary: Optional prior compacted summary to fold forward.

    Returns:
        Compact summary string ready to prepend to the sliding window.
    """
    if not turns:
        return previous_summary.strip()

    settings = get_settings()
    if not settings.is_live_mode:
        return _deterministic_compact_summary(turns, previous_summary)

    formatted_turns = "\n".join(
        f"[{t.get('role', 'user')}] {str(t.get('content') or t.get('text') or '')[:1200]}"
        for t in turns
    )
    prompt = (
        f"Previous Summary:\n{previous_summary or 'None'}\n\n"
        f"Turns to Compact:\n{formatted_turns}\n\n"
        "Produce the updated compact working summary:"
    )

    try:
        agent = build_summary_agent()
        session_service = InMemorySessionService()
        session = await session_service.create_session(
            app_name="resume_compaction",
            user_id="system",
        )
        runner = Runner(
            app_name="resume_compaction",
            agent=agent,
            session_service=session_service,
        )
        user_msg = types.Content(role="user", parts=[types.Part(text=prompt)])
        final_chunks: list[str] = []
        async for event in runner.run_async(
            user_id="system",
            session_id=session.id,
            new_message=user_msg,
        ):
            content = getattr(event, "content", None)
            if content and getattr(content, "parts", None):
                for part in content.parts:
                    text = getattr(part, "text", None)
                    if text:
                        final_chunks.append(text)
        summary = "\n".join(final_chunks).strip()
        if summary:
            return summary
    except Exception as exc:
        logger.warning(
            "live_summary_agent_failed_fallback",
            error=str(exc),
        )

    return _deterministic_compact_summary(turns, previous_summary)
