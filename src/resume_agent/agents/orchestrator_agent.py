"""Root Resume Orchestrator ADK agent wiring all 4 specialist agents via A2A or AgentTool."""

from __future__ import annotations

import json
from typing import Any

import httpx
from google.adk.agents import LlmAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.runners import Runner
from google.adk.tools import AgentTool
from google.genai import types
from opentelemetry import propagate, trace

from resume_agent.agents.candidate_research_agent import build_candidate_research_agent
from resume_agent.agents.job_description_agent import build_job_description_agent
from resume_agent.agents.latex_pipeline_agent import build_latex_pipeline_agent
from resume_agent.agents.pdf_parser_agent import build_pdf_parser_agent
from resume_agent.config.settings import ModelRouter, get_settings
from resume_agent.memory.session_store import build_adk_session_service
from resume_agent.observability.logging import get_logger
from resume_agent.plugins.guardrails import SecurityGuardrailPlugin
from resume_agent.plugins.intent_outcome import IntentOutcomePlugin
from resume_agent.schemas.models import ToolResponse

logger = get_logger("agents.orchestrator")
tracer = trace.get_tracer(__name__)

AGENT_NAME = "resume_orchestrator_agent"

_ORCHESTRATOR_INSTRUCTION = """You are the Principal Resume Architect & Workflow Orchestrator Agent.

MISSION:
Coordinate specialist agents over the A2A mesh to produce accurate, ATS-optimized,
Jake Gutierrez LaTeX resumes compiled to clean PDFs, while enforcing Human-in-the-Loop
(HITL) verification and strict factual integrity.

SPECIALIST AGENTS AVAILABLE TO YOU:
1. `job_description` (`delegate_job_research_a2a` / `job_description_research_agent`):
   Researches target job roles, companies, responsibilities, and ATS keywords.
2. `pdf_parser` (`delegate_pdf_parser_a2a` / `pdf_resume_parser_agent`):
   Extracts text and structured sections from uploaded PDF resumes and flags ATS gaps.
3. `candidate_research` (`delegate_candidate_research_a2a` / `candidate_profile_research_agent`):
   Searches public web and LinkedIn (`site:linkedin.com/in`) to draft candidate profiles.
4. `latex_pipeline` (`delegate_latex_pipeline_a2a` / `latex_resume_pipeline_agent`):
   Two-stage SequentialAgent that renders Jake Gutierrez LaTeX and compiles PDF via pdflatex.

WORKFLOW CONSTITUTION:
1. IDENTIFY THE USER PATH:
   - Path A (Target Role / From Scratch): Research the target job first, gather or
     confirm the candidate's experience/education/projects/skills, request HITL
     confirmation on the structured draft, then invoke `latex_pipeline`.
   - Path B (Revise Uploaded PDF): Invoke `pdf_parser` on the uploaded PDF path,
     optionally invoke `job_description` for target-role alignment, highlight gaps
     and proposed upgrades for user approval, then invoke `latex_pipeline`.
   - Path C (Name / LinkedIn Public Discovery): Invoke `candidate_research`. ALWAYS
     present the synthesized `gemini_summary` and `confidence_notes` and require
     explicit user confirmation/corrections BEFORE invoking `latex_pipeline`.
2. FACTUAL & HITL GUARDRAILS:
   - NEVER fabricate employers, degrees, dates, or quantified metrics.
   - If any profile detail is inferred from public sources or demo placeholders,
     explicitly ask the user to verify or edit it before compiling the final PDF.
3. GUIDED ERROR RECOVERY:
   - Every specialist tool returns a `ToolResponse` envelope (`status`, `data`,
     `error_code`, `error_message`, `recovery_instructions`).
   - On `status == "error"`, read `recovery_instructions`, fix arguments or prompt
     the user for the missing input, and retry cleanly.
4. FINAL DELIVERY:
   - Confirm compiled PDF `artifact_id`, `pdf_path`, `tex_path`, and `page_count`
     from `latex_pipeline` before summarizing changes to the user.
"""


async def _invoke_a2a_endpoint(
    agent_slug: str,
    task_description: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Invokes a specialist agent over HTTP A2A with OpenTelemetry traceparent propagation."""
    settings = get_settings()
    endpoint = f"{settings.a2a_base_url.rstrip('/')}/a2a/{agent_slug}/invoke"

    with tracer.start_as_current_span(f"a2a.client.invoke.{agent_slug}") as span:
        span.set_attribute("a2a.agent_slug", agent_slug)
        span.set_attribute("a2a.endpoint", endpoint)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        propagate.inject(headers)

        logger.info(
            "a2a_client_intent",
            agent_slug=agent_slug,
            endpoint=endpoint,
            traceparent=headers.get("traceparent", ""),
        )

        payload = {
            "task": task_description,
            "params": params,
        }
        is_local = any(host in endpoint for host in ("127.0.0.1", "localhost", "::1"))
        try:
            async with httpx.AsyncClient(timeout=30.0, trust_env=not is_local) as client:
                response = await client.post(endpoint, json=payload, headers=headers)
                response.raise_for_status()
                result = response.json()
            logger.info(
                "a2a_client_outcome",
                agent_slug=agent_slug,
                http_status=response.status_code,
                result_status=result.get("status", "unknown"),
            )
            span.set_attribute("a2a.result_status", str(result.get("status", "unknown")))
            return result
        except httpx.HTTPError as exc:
            logger.warning("a2a_client_failed", agent_slug=agent_slug, error=str(exc))
            span.record_exception(exc)
            return ToolResponse(
                status="error",
                error_code="A2A_MESH_UNREACHABLE",
                error_message=f"Failed to invoke A2A specialist '{agent_slug}': {exc}",
                recovery_instructions=(
                    f"Ensure the A2A mesh server is running at {settings.a2a_base_url} "
                    f"or verify agent '{agent_slug}' is registered at /agents."
                ),
            ).model_dump()


async def delegate_job_research_a2a(
    job_title: str,
    company: str = "",
    seniority: str = "",
    job_description_text: str = "",
) -> dict[str, Any]:
    """Delegates target job role and ATS keyword research to the A2A Job Description Agent.

    Args:
        job_title: Target job title (e.g., "Senior Software Engineer").
        company: Optional target company name.
        seniority: Optional seniority level (e.g., "Senior", "Staff").
        job_description_text: Optional pasted job description text.

    Returns:
        ToolResponse dictionary from the Job Description specialist agent.
    """
    return await _invoke_a2a_endpoint(
        "job_description",
        f"Research target role '{job_title}' at '{company or 'General Industry'}'",
        {
            "job_title": job_title,
            "company": company,
            "seniority": seniority,
            "job_description_text": job_description_text,
        },
    )


async def delegate_pdf_parser_a2a(
    pdf_path: str,
    revision_goals: str = "",
) -> dict[str, Any]:
    """Delegates PDF resume extraction and gap analysis to the A2A PDF Parser Agent.

    Args:
        pdf_path: Local filesystem path to the uploaded PDF resume.
        revision_goals: Optional target role or user revision goals.

    Returns:
        ToolResponse dictionary containing ParsedResumeOutput or recovery instructions.
    """
    return await _invoke_a2a_endpoint(
        "pdf_parser",
        f"Extract and audit PDF resume at '{pdf_path}'",
        {
            "pdf_path": pdf_path,
            "revision_goals": revision_goals,
        },
    )


async def delegate_candidate_research_a2a(
    person_name: str,
    context_hint: str = "",
    linkedin_url: str = "",
) -> dict[str, Any]:
    """Delegates public web and LinkedIn research to the A2A Candidate Research Agent.

    Args:
        person_name: Candidate full name.
        context_hint: Optional disambiguation hint (company, school, location).
        linkedin_url: Optional public LinkedIn profile URL.

    Returns:
        ToolResponse dictionary containing CandidateProfileOutput with verification notes.
    """
    return await _invoke_a2a_endpoint(
        "candidate_research",
        f"Research public background for '{person_name}'",
        {
            "person_name": person_name,
            "context_hint": context_hint,
            "linkedin_url": linkedin_url,
        },
    )


async def delegate_latex_pipeline_a2a(
    profile_json: str,
    output_name: str = "resume",
) -> dict[str, Any]:
    """Delegates Jake Gutierrez LaTeX rendering and PDF compilation to the A2A LaTeX Pipeline Agent.

    Args:
        profile_json: JSON string matching the `ResumeProfile` schema.
        output_name: Base filename prefix for generated PDF and .tex artifacts.

    Returns:
        ToolResponse dictionary containing LatexCompilationResult (`artifact_id`,
        `pdf_path`, `tex_path`, `page_count`) or LaTeX recovery instructions.
    """
    try:
        json.loads(profile_json)
    except json.JSONDecodeError as exc:
        return ToolResponse(
            status="error",
            error_code="INVALID_PROFILE_JSON",
            error_message=f"profile_json is not valid JSON: {exc}",
            recovery_instructions="Format profile_json as valid JSON matching ResumeProfile and retry.",
        ).model_dump()

    return await _invoke_a2a_endpoint(
        "latex_pipeline",
        f"Render Jake Gutierrez LaTeX and compile PDF '{output_name}'",
        {
            "profile_json": profile_json,
            "output_name": output_name,
        },
    )


def build_remote_a2a_subagents(base_url: str | None = None) -> list[RemoteA2aAgent]:
    """Builds ADK RemoteA2aAgent proxies pointing to each A2A AgentCard URL."""
    base = (base_url or get_settings().a2a_base_url).rstrip("/")
    specs = [
        ("job_description_research_agent", "job_description", "Researches job roles and ATS keywords."),
        ("pdf_resume_parser_agent", "pdf_parser", "Extracts structured resumes from PDFs."),
        ("candidate_profile_research_agent", "candidate_research", "Researches public candidate profiles."),
        ("latex_resume_pipeline_agent", "latex_pipeline", "Renders Jake LaTeX and compiles PDF."),
    ]
    return [
        RemoteA2aAgent(
            name=name,
            description=desc,
            agent_card=f"{base}/a2a/{slug}/.well-known/agent-card.json",
        )
        for name, slug, desc in specs
    ]


def build_orchestrator_agent(
    use_a2a_mesh: bool = True,
    use_remote_a2a_agents: bool = False,
) -> LlmAgent:
    """Builds the root ADK LlmAgent orchestrator wiring all 4 specialist agents.

    Args:
        use_a2a_mesh: When True (default), equips the orchestrator with A2A HTTP
            delegation tools propagating OpenTelemetry `traceparent` headers.
            When False, wires the 4 local ADK specialist agents via `AgentTool`.
        use_remote_a2a_agents: When True alongside `use_a2a_mesh`, wraps ADK
            `RemoteA2aAgent` proxies in `AgentTool` instead of direct HTTP wrappers.

    Returns:
        Configured root `LlmAgent` (`resume_orchestrator_agent`).
    """
    settings = get_settings()
    model_name = ModelRouter(settings).for_role("orchestrator")

    if use_a2a_mesh and use_remote_a2a_agents:
        tools: list[Any] = [
            AgentTool(agent=remote_agent)
            for remote_agent in build_remote_a2a_subagents(settings.a2a_base_url)
        ]
    elif use_a2a_mesh:
        tools = [
            delegate_job_research_a2a,
            delegate_pdf_parser_a2a,
            delegate_candidate_research_a2a,
            delegate_latex_pipeline_a2a,
        ]
    else:
        tools = [
            AgentTool(agent=build_job_description_agent()),
            AgentTool(agent=build_pdf_parser_agent()),
            AgentTool(agent=build_candidate_research_agent()),
            AgentTool(agent=build_latex_pipeline_agent()),
        ]

    return LlmAgent(
        name=AGENT_NAME,
        model=model_name,
        description=(
            "Root resume workflow orchestrator coordinating job research, PDF parsing, "
            "candidate public discovery, HITL verification, and LaTeX PDF compilation."
        ),
        instruction=_ORCHESTRATOR_INSTRUCTION,
        tools=tools,
    )


async def run_orchestrator_turn(
    session_id: str,
    user_id: str,
    prompt: str,
) -> str | None:
    """Executes a single orchestrator turn through ADK Runner in live mode.

    Builds an ADK `Runner` backed by `build_orchestrator_agent(use_a2a_mesh=True)`,
    `build_adk_session_service(get_settings())`, `SecurityGuardrailPlugin`, and
    `IntentOutcomePlugin`. Returns `None` cleanly when running in demo mode or
    if live execution fails.

    Args:
        session_id: Persistent session identifier.
        user_id: User identifier associated with the session.
        prompt: User prompt text for this conversation turn.

    Returns:
        Orchestrator response text on live success, or `None` in demo mode / on failure.
    """
    settings = get_settings()
    if not settings.is_live_mode or not prompt or not prompt.strip():
        return None

    app_name = "resume_orchestrator"
    try:
        session_service = build_adk_session_service(settings)
        try:
            existing = await session_service.get_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id,
            )
            if existing is None:
                await session_service.create_session(
                    app_name=app_name,
                    user_id=user_id,
                    session_id=session_id,
                )
        except Exception as exc:
            from google.adk.sessions import InMemorySessionService

            logger.warning(
                "orchestrator_adk_session_fallback",
                session_id=session_id,
                error=str(exc),
            )
            session_service = InMemorySessionService()
            await session_service.create_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id,
            )

        runner = Runner(
            app_name=app_name,
            agent=build_orchestrator_agent(use_a2a_mesh=True),
            session_service=session_service,
            plugins=[SecurityGuardrailPlugin(), IntentOutcomePlugin()],
        )
        user_msg = types.Content(role="user", parts=[types.Part(text=prompt)])

        final_chunks: list[str] = []
        all_chunks: list[str] = []
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=user_msg,
        ):
            content = getattr(event, "content", None)
            if not (content and getattr(content, "parts", None)):
                continue
            event_texts = [
                part.text for part in content.parts if getattr(part, "text", None)
            ]
            if not event_texts:
                continue
            all_chunks.extend(event_texts)
            is_final = getattr(event, "is_final_response", None)
            if callable(is_final) and is_final():
                final_chunks.extend(event_texts)

        reply = "\n".join(final_chunks or all_chunks).strip()
        return reply or None
    except Exception as exc:
        logger.warning(
            "orchestrator_live_turn_failed",
            session_id=session_id,
            user_id=user_id,
            error=str(exc),
        )
        return None
