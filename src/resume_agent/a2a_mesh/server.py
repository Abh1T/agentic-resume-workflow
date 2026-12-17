"""Lightweight Starlette/ASGI A2A mesh server exposing all 4 specialist agents."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import threading
import time
import uuid
from typing import Any

import uvicorn
from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from resume_agent.agents import build_all_agent_cards
from resume_agent.config.settings import get_settings
from resume_agent.observability.logging import configure_logging, get_logger
from resume_agent.observability.tracing import configure_tracing
from resume_agent.schemas.models import ToolResponse
from resume_agent.tools.job_search_tools import research_target_job_role
from resume_agent.tools.latex_tools import (
    compile_resume_latex_to_pdf,
    render_jake_resume_latex,
)
from resume_agent.tools.pdf_parser_tools import extract_resume_pdf_content
from resume_agent.tools.profile_search_tools import research_candidate_public_profile

logger = get_logger("a2a_mesh.server")
tracer = trace.get_tracer(__name__)

SPECIALIST_SLUGS = (
    "job_description",
    "pdf_parser",
    "candidate_research",
    "latex_pipeline",
)


async def _run_latex_pipeline_via_adk(
    profile_json: str,
    output_name: str,
) -> dict[str, Any] | None:
    """Attempts to run the 2-stage SequentialAgent LaTeX pipeline via ADK Runner."""
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from resume_agent.agents.latex_pipeline_agent import build_latex_pipeline_agent
    from resume_agent.plugins.guardrails import SecurityGuardrailPlugin
    from resume_agent.plugins.intent_outcome import IntentOutcomePlugin

    session_service = InMemorySessionService()
    app_name = "a2a_latex_pipeline"
    user_id = "a2a_mesh"
    session = await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
    )
    runner = Runner(
        app_name=app_name,
        agent=build_latex_pipeline_agent(),
        session_service=session_service,
        plugins=[SecurityGuardrailPlugin(), IntentOutcomePlugin()],
    )
    prompt = (
        "Render and compile a Jake Gutierrez LaTeX resume PDF.\n"
        f"output_name: {output_name}\n"
        f"profile_json:\n{profile_json}"
    )
    user_msg = types.Content(role="user", parts=[types.Part(text=prompt)])

    latest_compile_result: dict[str, Any] | None = None
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session.id,
        new_message=user_msg,
    ):
        for func_resp in event.get_function_responses():
            if func_resp.name == "compile_resume_latex_to_pdf" and isinstance(
                func_resp.response, dict
            ):
                latest_compile_result = dict(func_resp.response)

    if latest_compile_result and (
        latest_compile_result.get("status") == "success"
        or latest_compile_result.get("error_code") == "LATEX_SECURITY_VIOLATION"
    ):
        return latest_compile_result
    return None


def _execute_latex_pipeline(params: dict[str, Any]) -> dict[str, Any]:
    """Executes the 2-stage LaTeX pipeline: ADK SequentialAgent in live mode or deterministic fallback."""
    latex_source = params.get("latex_source", "")
    profile_json = params.get("profile_json")
    output_name = str(params.get("output_name") or "resume")

    if not latex_source:
        if profile_json is None and "profile" in params:
            profile_json = json.dumps(params["profile"])
        elif isinstance(profile_json, dict):
            profile_json = json.dumps(profile_json)
        elif profile_json is None:
            profile_json = ""

        if get_settings().is_live_mode:
            try:
                try:
                    asyncio.get_running_loop()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        adk_result = pool.submit(
                            asyncio.run,
                            _run_latex_pipeline_via_adk(str(profile_json), output_name),
                        ).result()
                except RuntimeError:
                    adk_result = asyncio.run(
                        _run_latex_pipeline_via_adk(str(profile_json), output_name)
                    )
                if adk_result is not None:
                    return adk_result
            except Exception as exc:
                logger.warning(
                    "adk_latex_pipeline_fallback",
                    error=str(exc),
                )

        render_resp = render_jake_resume_latex(profile_json=str(profile_json))
        if render_resp.get("status") != "success":
            return render_resp
        latex_source = render_resp["data"]["latex_source"]

    return compile_resume_latex_to_pdf(
        latex_source=str(latex_source),
        output_name=output_name,
    )


def _dispatch_specialist(agent_name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Routes an A2A invocation payload to the requested specialist implementation."""
    if agent_name == "job_description":
        return research_target_job_role(
            job_title=str(params.get("job_title", "")),
            company=str(params.get("company", "")),
            seniority=str(params.get("seniority", "")),
            job_description_text=str(params.get("job_description_text", "")),
        )
    if agent_name == "pdf_parser":
        return extract_resume_pdf_content(
            pdf_path=str(params.get("pdf_path", "")),
            revision_goals=str(params.get("revision_goals", "")),
            pdf_base64=str(params.get("pdf_base64", "")),
            filename=str(params.get("filename", "uploaded_resume.pdf")),
        )
    if agent_name == "candidate_research":
        return research_candidate_public_profile(
            person_name=str(params.get("person_name", "")),
            context_hint=str(params.get("context_hint", "")),
            linkedin_url=str(params.get("linkedin_url", "")),
        )
    if agent_name == "latex_pipeline":
        return _execute_latex_pipeline(params)

    return ToolResponse(
        status="error",
        error_code="UNKNOWN_A2A_AGENT",
        error_message=f"Unknown A2A specialist agent: '{agent_name}'.",
        recovery_instructions=f"Choose one of: {', '.join(SPECIALIST_SLUGS)}.",
    ).model_dump()


def _extract_params_from_rpc(body: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Extracts structured params and task text from direct or JSON-RPC A2A payloads."""
    if "params" in body and isinstance(body["params"], dict):
        rpc_params = body["params"]
        # Standard A2A JSON-RPC message/send or tasks/send shape
        if "message" in rpc_params and isinstance(rpc_params["message"], dict):
            parts = rpc_params["message"].get("parts") or []
            extracted: dict[str, Any] = {}
            text_chunks: list[str] = []
            for part in parts:
                if isinstance(part, dict):
                    if isinstance(part.get("data"), dict):
                        extracted.update(part["data"])
                    elif "text" in part and isinstance(part["text"], str):
                        text_chunks.append(part["text"])
                        try:
                            maybe_json = json.loads(part["text"])
                            if isinstance(maybe_json, dict):
                                extracted.update(maybe_json)
                        except json.JSONDecodeError:
                            pass
            return extracted, "\n".join(text_chunks)
        return rpc_params, str(body.get("task") or "")

    return body, str(body.get("task") or "")


def create_a2a_app(base_url: str | None = None) -> Starlette:
    """Creates the Starlette ASGI application serving A2A AgentCards and task endpoints."""
    configure_logging()
    configure_tracing()
    settings = get_settings()
    resolved_base_url = (base_url or settings.a2a_base_url).rstrip("/")

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "agents": list(SPECIALIST_SLUGS)})

    async def list_agents(request: Request) -> JSONResponse:
        req_base = str(request.base_url).rstrip("/") or resolved_base_url
        cards = build_all_agent_cards(req_base)
        return JSONResponse(
            {
                "base_url": req_base,
                "count": len(cards),
                "agents": cards,
            }
        )

    async def get_agent_card(request: Request) -> JSONResponse:
        agent_name = request.path_params["agent_name"]
        req_base = str(request.base_url).rstrip("/") or resolved_base_url
        cards = build_all_agent_cards(req_base)
        card = cards.get(agent_name)
        if not card:
            return JSONResponse(
                {
                    "error": f"Unknown agent '{agent_name}'",
                    "available_agents": list(cards.keys()),
                },
                status_code=404,
            )
        return JSONResponse(card)

    async def invoke_agent(request: Request) -> JSONResponse:
        agent_name = request.path_params["agent_name"]
        if agent_name not in SPECIALIST_SLUGS:
            return JSONResponse(
                ToolResponse(
                    status="error",
                    error_code="UNKNOWN_A2A_AGENT",
                    error_message=f"Agent '{agent_name}' is not registered on the A2A mesh.",
                    recovery_instructions=f"Use one of: {', '.join(SPECIALIST_SLUGS)}.",
                ).model_dump(),
                status_code=404,
            )

        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                ToolResponse(
                    status="error",
                    error_code="INVALID_A2A_JSON",
                    error_message=f"Invalid JSON request body: {exc}",
                    recovery_instructions="Send a valid JSON payload with `params`.",
                ).model_dump(),
                status_code=400,
            )

        parent_ctx = propagate.extract(dict(request.headers))
        token = otel_context.attach(parent_ctx)
        try:
            with tracer.start_as_current_span(f"a2a.server.invoke.{agent_name}") as span:
                span_ctx = span.get_span_context()
                trace_id_hex = format(span_ctx.trace_id, "032x") if span_ctx.trace_id else ""
                span.set_attribute("a2a.agent_name", agent_name)
                span.set_attribute("http.route", f"/a2a/{agent_name}/invoke")

                params, task_desc = _extract_params_from_rpc(body if isinstance(body, dict) else {})
                logger.info(
                    "a2a_server_intent",
                    agent=agent_name,
                    trace_id=trace_id_hex,
                    task=task_desc[:120],
                )

                result = await asyncio.to_thread(_dispatch_specialist, agent_name, params)
                span.set_attribute("a2a.result_status", str(result.get("status", "unknown")))
                logger.info(
                    "a2a_server_outcome",
                    agent=agent_name,
                    trace_id=trace_id_hex,
                    status=result.get("status", "unknown"),
                )
                return JSONResponse(
                    {
                        **result,
                        "a2a_agent": agent_name,
                        "trace_id": trace_id_hex,
                    }
                )
        finally:
            otel_context.detach(token)

    async def jsonrpc_agent(request: Request) -> JSONResponse:
        agent_name = request.path_params["agent_name"]
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
                status_code=400,
            )

        rpc_id = body.get("id") if isinstance(body, dict) else None
        if agent_name not in SPECIALIST_SLUGS:
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {"code": -32601, "message": f"Agent '{agent_name}' not found"},
                },
                status_code=404,
            )

        parent_ctx = propagate.extract(dict(request.headers))
        token = otel_context.attach(parent_ctx)
        try:
            with tracer.start_as_current_span(f"a2a.server.jsonrpc.{agent_name}") as span:
                span_ctx = span.get_span_context()
                trace_id_hex = format(span_ctx.trace_id, "032x") if span_ctx.trace_id else ""
                params, task_desc = _extract_params_from_rpc(body if isinstance(body, dict) else {})
                logger.info(
                    "a2a_jsonrpc_intent",
                    agent=agent_name,
                    method=body.get("method", "unknown"),
                    trace_id=trace_id_hex,
                    task=task_desc[:120],
                )
                result = await asyncio.to_thread(_dispatch_specialist, agent_name, params)
                task_id = str(uuid.uuid4())
                state = "completed" if result.get("status") == "success" else "failed"
                logger.info(
                    "a2a_jsonrpc_outcome",
                    agent=agent_name,
                    task_id=task_id,
                    state=state,
                    trace_id=trace_id_hex,
                )
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": rpc_id,
                        "result": {
                            "id": task_id,
                            "contextId": str(uuid.uuid4()),
                            "status": {"state": state},
                            "artifacts": [
                                {
                                    "artifactId": str(uuid.uuid4()),
                                    "parts": [{"kind": "data", "data": result}],
                                }
                            ],
                            "metadata": {"trace_id": trace_id_hex, "agent": agent_name},
                        },
                    }
                )
        finally:
            otel_context.detach(token)

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/agents", list_agents, methods=["GET"]),
        Route("/a2a/{agent_name}/.well-known/agent-card.json", get_agent_card, methods=["GET"]),
        Route("/a2a/{agent_name}/invoke", invoke_agent, methods=["POST"]),
        Route("/a2a/{agent_name}", jsonrpc_agent, methods=["POST"]),
    ]
    return Starlette(debug=False, routes=routes)


def start_a2a_server_background(
    host: str | None = None,
    port: int | None = None,
    startup_timeout: float = 5.0,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Starts the A2A ASGI server in a background daemon thread for single-process launch.

    Args:
        host: Bind host (defaults to `settings.a2a_host`).
        port: Bind port (defaults to `settings.a2a_port`).
        startup_timeout: Seconds to wait for the Uvicorn server to enter started state.

    Returns:
        Tuple of `(uvicorn.Server, threading.Thread)` so callers can cleanly shut
        down the server by setting `server.should_exit = True`.
    """
    settings = get_settings()
    bind_host = host or settings.a2a_host
    bind_port = port if port is not None else settings.a2a_port
    app = create_a2a_app(base_url=f"http://{bind_host}:{bind_port}")

    config = uvicorn.Config(
        app=app,
        host=bind_host,
        port=bind_port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )
    server = uvicorn.Server(config=config)

    thread = threading.Thread(
        target=server.run,
        name=f"a2a-mesh-{bind_host}:{bind_port}",
        daemon=True,
    )
    thread.start()

    deadline = time.monotonic() + startup_timeout
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)

    if not server.started:
        logger.warning("a2a_server_start_timeout", startup_timeout=startup_timeout)
    else:
        logger.info("a2a_server_listening", url=f"http://{bind_host}:{bind_port}")

    return server, thread


def stop_a2a_server_background(
    server: uvicorn.Server,
    thread: threading.Thread,
    timeout: float = 3.0,
) -> None:
    """Gracefully stops a background A2A Uvicorn server started via start_a2a_server_background."""
    server.should_exit = True
    thread.join(timeout=timeout)
