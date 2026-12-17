"""Flask web application hosting the A2UI ResumeCraft AI interface and API."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from flask import Flask, jsonify, render_template, request, send_from_directory

from resume_agent.agents import build_all_agent_cards
from resume_agent.agents.summary_agent import summarize_turns

try:
    from resume_agent.agents.orchestrator_agent import run_orchestrator_turn
except ImportError:  # pragma: no cover - resolved when orchestrator helper is present
    run_orchestrator_turn = None  # type: ignore[assignment]
from resume_agent.config import ModelRouter, Settings, get_secret_provider, get_settings
from resume_agent.memory import (
    ContextCompactionManager,
    get_memory_consolidator,
    get_session_store,
)
from resume_agent.observability import (
    configure_logging,
    configure_tracing,
    get_logger,
    get_recent_logs,
    get_recent_spans,
    get_trace_headers,
    get_tracer,
)
from resume_agent.plugins import (
    IntentOutcomePlugin,
    SecurityGuardrailPlugin,
    get_hitl_manager,
)
from resume_agent.schemas.models import ResumeProfile
from resume_agent.tools import (
    compile_resume_latex_to_pdf,
    extract_resume_pdf_content,
    render_jake_resume_latex,
    research_candidate_public_profile,
    research_target_job_role,
)
from resume_agent.ui.a2ui_builder import (
    build_candidate_verification_surface,
    build_compaction_banner,
    build_compiled_resume_surface,
    build_error_recovery_surface,
    build_hitl_approval_surface,
    build_job_research_surface,
    build_pdf_revision_surface,
)

_SAFE_ARTIFACT_RE = re.compile(r"^[a-zA-Z0-9._-]+\.(pdf|tex)$")


def _run_async(coro):
    """Executes an async coroutine safely from synchronous Flask handlers."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    return loop.run_until_complete(coro)


def _invoke_a2a_agent(
    settings: Settings,
    agent_slug: str,
    payload: dict[str, Any],
    intent_plugin: IntentOutcomePlugin,
) -> dict[str, Any]:
    """Invokes a specialist agent over the A2A HTTP mesh with OpenTelemetry propagation.

    Falls back to direct in-process tool execution if the standalone A2A mesh
    server is not reachable (e.g., during isolated Flask test-client runs).
    """
    tracer = get_tracer("resume_agent.ui.a2a_client")
    a2a_logger = get_logger("resume_agent.ui.a2a_client")
    url = f"{settings.a2a_base_url}/a2a/{agent_slug}/invoke"
    start = time.perf_counter()
    token = intent_plugin.log_intent(
        kind="tool",
        name=f"a2a.{agent_slug}",
        payload=payload,
        rationale=f"Delegate {agent_slug} task via A2A protocol.",
    )

    with tracer.start_as_current_span(f"a2a.client.{agent_slug}") as span:
        span.set_attribute("a2a.agent", agent_slug)
        span.set_attribute("a2a.url", url)
        headers = get_trace_headers()

        try:
            with httpx.Client(timeout=30.0, trust_env=False) as client:
                resp = client.post(url, json={"params": payload}, headers=headers)
                if resp.status_code == 200:
                    body = resp.json()
                    result = body.get("result", body)
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    intent_plugin.log_outcome(
                        kind="tool",
                        name=f"a2a.{agent_slug}",
                        status=result.get("status", "success"),
                        latency_ms=latency_ms,
                        payload=result,
                        token=token,
                    )
                    return result
        except (httpx.HTTPError, ValueError) as exc:
            a2a_logger.debug(
                "a2a_client_fallback_direct",
                agent_slug=agent_slug,
                url=url,
                error=str(exc),
            )

        # Clean in-process fallback when A2A mesh is not bound to a port
        result = _fallback_direct_invoke(agent_slug, payload)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        intent_plugin.log_outcome(
            kind="tool",
            name=f"a2a.{agent_slug}",
            status=result.get("status", "success"),
            latency_ms=latency_ms,
            payload=result,
            token=token,
        )
        return result


def _fallback_direct_invoke(agent_slug: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Direct in-process fallback for specialist agents."""
    if agent_slug == "job_description":
        return research_target_job_role(
            job_title=str(payload.get("job_title", "Software Engineer")),
            company=str(payload.get("company", "")),
            seniority=str(payload.get("seniority", "")),
            job_description_text=str(payload.get("job_description_text", "")),
        )
    if agent_slug == "candidate_research":
        return research_candidate_public_profile(
            person_name=str(payload.get("person_name", "")),
            context_hint=str(payload.get("context_hint", "")),
            linkedin_url=str(payload.get("linkedin_url", "")),
        )
    if agent_slug == "pdf_parser":
        return extract_resume_pdf_content(
            pdf_path=str(payload.get("pdf_path", "")),
            revision_goals=str(payload.get("revision_goals", "")),
            pdf_base64=str(payload.get("pdf_base64", "")),
            filename=str(payload.get("filename", "")),
        )
    if agent_slug == "latex_pipeline":
        latex_source = str(payload.get("latex_source", ""))
        if not latex_source and "profile" in payload:
            render_res = render_jake_resume_latex(json.dumps(payload["profile"]))
            if render_res.get("status") != "success":
                return render_res
            latex_source = render_res["data"]["latex_source"]
        return compile_resume_latex_to_pdf(
            latex_source=latex_source,
            output_name=str(payload.get("output_name", "resume")),
        )
    return {
        "status": "error",
        "error_code": "UNKNOWN_A2A_AGENT",
        "error_message": f"Unknown A2A agent '{agent_slug}'.",
        "recovery_instructions": "Use one of: job_description, pdf_parser, candidate_research, latex_pipeline.",
    }


def _tailor_profile_with_keywords(
    profile_dict: dict[str, Any],
    job_data: dict[str, Any] | None,
    revision_notes: str = "",
) -> dict[str, Any]:
    """Merges discovered ATS keywords and revision notes into a ResumeProfile dict."""
    profile = ResumeProfile.model_validate(profile_dict)
    if job_data:
        ats_keywords = list(job_data.get("ats_keywords", []))
        existing_lower = {
            s.lower()
            for s in (
                profile.skills.languages
                + profile.skills.frameworks
                + profile.skills.developer_tools
                + profile.skills.libraries
            )
        }
        for kw in ats_keywords[:4]:
            if kw.lower() not in existing_lower:
                profile.skills.developer_tools.append(kw)
                existing_lower.add(kw.lower())
    if revision_notes and profile.experience:
        note_clean = revision_notes.strip()
        if note_clean and len(note_clean) <= 180:
            profile.experience[0].bullets.append(
                f"Tailored focus: {note_clean}"
            )
    return profile.model_dump()


def _current_trace_id() -> str:
    """Returns current OpenTelemetry trace_id hex string if active."""
    from opentelemetry import trace

    span = trace.get_current_span()
    ctx = span.get_span_context() if span else None
    if ctx and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return uuid.uuid4().hex


def create_app(settings: Settings | None = None) -> Flask:
    """Creates and configures the Flask web application."""
    cfg = settings or get_settings()
    get_secret_provider().configure_runtime_credentials()
    configure_logging()
    configure_tracing()

    logger = get_logger("resume_agent.ui.app")
    tracer = get_tracer("resume_agent.ui.app")
    session_store = get_session_store()
    memory_consolidator = get_memory_consolidator()
    hitl_manager = get_hitl_manager()
    intent_plugin = IntentOutcomePlugin()
    guardrail_plugin = SecurityGuardrailPlugin()
    compaction_manager = ContextCompactionManager(
        settings=cfg,
        summarizer_fn=summarize_turns,
    )
    model_router = ModelRouter(cfg)

    ui_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(ui_dir / "templates"),
        static_folder=str(ui_dir / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024  # 6 MB request cap

    # Instrument Flask with OpenTelemetry (idempotent guard)
    try:
        from opentelemetry.instrumentation.flask import FlaskInstrumentor

        if not getattr(app, "_otel_instrumented", False):
            FlaskInstrumentor().instrument_app(app)
            app._otel_instrumented = True  # type: ignore[attr-defined]
    except (ImportError, RuntimeError) as exc:
        logger.warning("flask_otel_instrumentation_skipped", error=str(exc))

    def _get_or_create_session(session_id: str | None) -> tuple[str, dict[str, Any]]:
        sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
        sess = session_store.get_or_create_session(
            session_id=sid,
            user_id="web_user",
            initial_state={
                "rolling_summary": "",
                "job_research": None,
                "candidate_profile": None,
                "draft_profile": None,
                "target_keywords": [],
            },
        )
        return sid, sess

    def _run_context_compaction(
        session_id: str,
        state: dict[str, Any],
        force: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        turns = session_store.get_turns(session_id)
        messages = [{"role": t["role"], "content": t["content"]} for t in turns]
        rolling_summary = str(state.get("rolling_summary", ""))

        compacted_msgs, new_summary, metrics = _run_async(
            compaction_manager.compact_if_needed(
                messages=messages,
                rolling_summary=rolling_summary,
                force=force,
            )
        )
        extra_surfaces: list[dict[str, Any]] = []
        if metrics.get("compacted"):
            session_store.replace_turns(session_id, compacted_msgs)
            state["rolling_summary"] = new_summary
            session_store.update_state(session_id, state, rolling_summary=new_summary)
            metrics["summary_preview"] = new_summary[:280]
            extra_surfaces.append(build_compaction_banner(metrics).model_dump())

        metrics["execution_mode"] = "live" if cfg.is_live_mode else "demo"
        metrics["models"] = {
            "orchestrator": model_router.for_role("orchestrator"),
            "research": model_router.for_role("job_research"),
            "latex_generator": model_router.for_role("latex_generator"),
            "summary": model_router.for_role("summary"),
        }
        return metrics, extra_surfaces

    def _validate_pending_gate(
        gate_id: str,
        session_id: str,
        state: dict[str, Any],
        action: str,
        recovery_hint: str,
        trace_id: str,
    ) -> tuple[dict[str, Any] | None, tuple[Any, int] | None]:
        gate = hitl_manager.get_gate(gate_id) if gate_id else None
        if (
            gate is None
            or gate.get("session_id") != session_id
            or gate.get("status") != "pending"
        ):
            surface = build_error_recovery_surface(
                error_code="INVALID_HITL_GATE",
                message=(
                    f"Missing, expired, already resolved, or cross-session HITL gate "
                    f"for action '{action}'."
                ),
                recovery=recovery_hint,
            ).model_dump()
            metrics, _ = _run_context_compaction(session_id, state)
            return None, (
                jsonify(
                    {
                        "session_id": session_id,
                        "reply": "Invalid or expired HITL confirmation gate.",
                        "surfaces": [surface],
                        "context_metrics": metrics,
                        "trace_id": trace_id,
                    }
                ),
                400,
            )
        return gate, None

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            execution_mode="Live Gemini" if cfg.is_live_mode else "Demo Mode",
            orchestrator_model=model_router.for_role("orchestrator"),
            research_model=model_router.for_role("job_research"),
        )

    @app.get("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "execution_mode": "live" if cfg.is_live_mode else "demo",
                "a2a_base_url": cfg.a2a_base_url,
            }
        )

    @app.get("/api/a2a/cards")
    def api_a2a_cards():
        with tracer.start_as_current_span("api.a2a_cards"):
            try:
                with httpx.Client(timeout=5.0, trust_env=False) as client:
                    resp = client.get(f"{cfg.a2a_base_url}/agents", headers=get_trace_headers())
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_agents = data.get("agents", data.get("cards", []))
                        cards = (
                            list(raw_agents.values())
                            if isinstance(raw_agents, dict)
                            else list(raw_agents)
                        )
                        return jsonify({"cards": cards, "source": "a2a_mesh"})
            except (httpx.HTTPError, ValueError) as exc:
                logger.debug("a2a_cards_fallback_local_registry", error=str(exc))
            cards = list(build_all_agent_cards(cfg.a2a_base_url).values())
            return jsonify({"cards": cards, "source": "local_registry"})

    @app.get("/api/observability/traces")
    def api_observability_traces():
        limit = min(int(request.args.get("limit", 50)), 200)
        return jsonify({"spans": get_recent_spans(limit=limit)})

    @app.get("/api/observability/logs")
    def api_observability_logs():
        limit = min(int(request.args.get("limit", 50)), 200)
        return jsonify({"logs": get_recent_logs(limit=limit)})

    @app.get("/api/artifacts/<path:filename>")
    def api_get_artifact(filename: str):
        if not _SAFE_ARTIFACT_RE.match(filename):
            return jsonify({"error": "Invalid artifact filename"}), 400
        artifacts_dir = Path(cfg.artifacts_dir).resolve()
        target = (artifacts_dir / filename).resolve()
        if not target.is_relative_to(artifacts_dir) or not target.is_file():
            return jsonify({"error": "Artifact not found"}), 404
        mimetype = "application/pdf" if filename.endswith(".pdf") else "text/plain; charset=utf-8"
        return send_from_directory(artifacts_dir, filename, mimetype=mimetype)

    @app.post("/api/chat")
    def api_chat():
        data = request.get_json(silent=True) or {}
        session_id, sess = _get_or_create_session(data.get("session_id"))
        state = dict(sess.get("state") or {})

        message = str(data.get("message", "")).strip()
        job_title = str(data.get("job_title", "")).strip()
        company = str(data.get("company", "")).strip()
        candidate_name = str(data.get("candidate_name", "")).strip()
        linkedin_url = str(data.get("linkedin_url", "")).strip()
        force_compaction = bool(data.get("force_compaction", False))

        with tracer.start_as_current_span("orchestrator.chat_turn") as span:
            span.set_attribute("session.id", session_id)
            trace_id = _current_trace_id()
            user_text = message or f"Build resume for {candidate_name or 'candidate'} targeting {job_title or 'role'} at {company or 'company'}"

            # Security guardrail: prompt injection detection
            is_safe, reason = guardrail_plugin.check_prompt_injection(user_text)
            if not is_safe:
                surface = build_error_recovery_surface(
                    error_code="PROMPT_INJECTION_BLOCKED",
                    message=reason or "Input blocked by security policy guardrail.",
                    recovery="Please provide legitimate resume details, target job role, or revision goals.",
                )
                metrics, _ = _run_context_compaction(session_id, state)
                return jsonify(
                    {
                        "session_id": session_id,
                        "reply": "Your request was blocked by the security guardrail.",
                        "surfaces": [surface.model_dump()],
                        "context_metrics": metrics,
                        "trace_id": trace_id,
                    }
                ), 400

            session_store.append_turn(session_id, "user", user_text)
            recalled = memory_consolidator.recall(user_id="web_user", query=user_text, limit=3)
            state["recalled_memories"] = recalled
            orchestrator_token = intent_plugin.log_intent(
                kind="agent",
                name="resume_orchestrator_agent",
                payload={"job_title": job_title, "company": company, "candidate_name": candidate_name},
                rationale="Coordinate A2A subagents to research job role, research candidate, and prepare HITL approval.",
            )

            surfaces: list[dict[str, Any]] = []
            reply_parts: list[str] = []
            t0 = time.perf_counter()

            # 1. Job Description Research via A2A
            if job_title:
                job_res = _invoke_a2a_agent(
                    cfg,
                    "job_description",
                    {
                        "job_title": job_title,
                        "company": company,
                        "job_description_text": message,
                    },
                    intent_plugin,
                )
                if job_res.get("status") == "success":
                    job_data = job_res["data"]
                    state["job_research"] = job_data
                    state["target_keywords"] = list(job_data.get("ats_keywords", []))
                    surfaces.append(build_job_research_surface(job_data).model_dump())
                    reply_parts.append(
                        f"Researched **{job_data.get('job_title')}** ({job_data.get('company')}) via A2A Job Description Agent."
                    )
                else:
                    surfaces.append(
                        build_error_recovery_surface(
                            error_code=job_res.get("error_code", "JOB_RESEARCH_ERROR"),
                            message=job_res.get("error_message", "Job research failed."),
                            recovery=job_res.get("recovery_instructions", "Retry with a clearer job title."),
                        ).model_dump()
                    )

            # 2. Candidate Profile Research via A2A (Google + LinkedIn) -> HITL Gate #1
            if candidate_name:
                cand_res = _invoke_a2a_agent(
                    cfg,
                    "candidate_research",
                    {
                        "person_name": candidate_name,
                        "context_hint": f"{job_title} {company}".strip(),
                        "linkedin_url": linkedin_url,
                    },
                    intent_plugin,
                )
                if cand_res.get("status") == "success":
                    cand_data = cand_res["data"]
                    state["candidate_profile"] = cand_data
                    inferred = cand_data.get("inferred_profile", {})
                    state["draft_profile"] = _tailor_profile_with_keywords(
                        inferred,
                        state.get("job_research"),
                        revision_notes=message if message and not job_title else "",
                    )
                    gate = hitl_manager.create_gate(
                        session_id=session_id,
                        action="confirm_candidate_profile",
                        payload={"candidate_profile": cand_data, "draft_profile": state["draft_profile"]},
                        summary=f"Verify discovered public profile for {candidate_name} before generating LaTeX.",
                    )
                    surfaces.append(
                        build_candidate_verification_surface(cand_data, gate["gate_id"]).model_dump()
                    )
                    reply_parts.append(
                        f"Found public background summary for **{candidate_name}**. Please confirm the profile card before I prepare the final LaTeX resume."
                    )
                else:
                    surfaces.append(
                        build_error_recovery_surface(
                            error_code=cand_res.get("error_code", "PROFILE_RESEARCH_ERROR"),
                            message=cand_res.get("error_message", "Candidate search failed."),
                            recovery=cand_res.get("recovery_instructions", "Provide full name and a context hint."),
                        ).model_dump()
                    )
            elif state.get("draft_profile"):
                # Existing draft profile (e.g., from PDF upload or prior turn) -> apply revision & HITL Gate #2
                tailored = _tailor_profile_with_keywords(
                    state["draft_profile"],
                    state.get("job_research"),
                    revision_notes=message,
                )
                state["draft_profile"] = tailored
                render_res = render_jake_resume_latex(json.dumps(tailored))
                latex_src = render_res.get("data", {}).get("latex_source", "")
                self_eval = guardrail_plugin.evaluate_resume_quality(
                    latex_source=latex_src,
                    target_keywords=state.get("target_keywords", []),
                    profile_name=tailored.get("full_name", "Candidate"),
                )
                gate = hitl_manager.create_gate(
                    session_id=session_id,
                    action="approve_resume_compilation",
                    payload={"profile": tailored, "latex_source": latex_src, "self_eval": self_eval.model_dump()},
                    summary="Approve tailored LaTeX resume before compiling to PDF.",
                )
                surfaces.append(
                    build_hitl_approval_surface(tailored, self_eval.model_dump(), gate["gate_id"]).model_dump()
                )
                reply_parts.append(
                    f"Updated your tailored resume (ATS self-eval: {self_eval.ats_score}/100). Review and click **Approve & Compile PDF** to run the LaTeX sequential pipeline."
                )

            if cfg.is_live_mode:
                orch_fn = run_orchestrator_turn
                if orch_fn is None:
                    from resume_agent.agents.orchestrator_agent import (
                        run_orchestrator_turn as orch_fn,
                    )
                try:
                    raw_orch = orch_fn(session_id, "web_user", user_text)
                    orch_out = _run_async(raw_orch) if inspect.isawaitable(raw_orch) else raw_orch
                    if isinstance(orch_out, dict):
                        orch_text = str(
                            orch_out.get("reply")
                            or orch_out.get("text")
                            or orch_out.get("response")
                            or ""
                        ).strip()
                    else:
                        orch_text = str(orch_out or "").strip()
                    if orch_text:
                        reply_parts.append(orch_text)
                except Exception as exc:
                    logger.warning(
                        "live_orchestrator_turn_failed",
                        session_id=session_id,
                        error=str(exc),
                    )

            if not reply_parts:
                reply_parts.append(
                    "Provide a Target Job Title, a Candidate Name (for Google + LinkedIn search), or upload a PDF resume to get started."
                )

            reply = " ".join(reply_parts)
            session_store.update_state(session_id, state)
            session_store.append_turn(session_id, "assistant", reply)

            # Async background memory consolidation (non-blocking)
            memory_consolidator.schedule_consolidation(
                session_id=session_id,
                user_id="web_user",
                turn_text=user_text,
                extracted_facts={
                    "target_role": job_title or None,
                    "target_company": company or None,
                    "candidate_name": candidate_name or None,
                },
            )

            # Context window sliding-window & >=80% compaction check
            metrics, compaction_surfaces = _run_context_compaction(
                session_id, state, force=force_compaction
            )
            surfaces = compaction_surfaces + surfaces

            intent_plugin.log_outcome(
                kind="agent",
                name="resume_orchestrator_agent",
                status="success",
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                payload={"surface_count": len(surfaces), "compacted": metrics.get("compacted", False)},
                token=orchestrator_token,
            )
            logger.info("chat_turn_completed", session_id=session_id, surface_count=len(surfaces))

            return jsonify(
                {
                    "session_id": session_id,
                    "reply": reply,
                    "surfaces": surfaces,
                    "context_metrics": metrics,
                    "trace_id": trace_id,
                }
            )

    @app.post("/api/upload-pdf")
    def api_upload_pdf():
        session_id, sess = _get_or_create_session(request.form.get("session_id"))
        state = dict(sess.get("state") or {})
        revision_goals = str(request.form.get("revision_goals", "")).strip()
        job_title = str(request.form.get("job_title", "")).strip()
        company = str(request.form.get("company", "")).strip()

        with tracer.start_as_current_span("orchestrator.upload_pdf") as span:
            span.set_attribute("session.id", session_id)
            trace_id = _current_trace_id()
            uploaded = request.files.get("file")
            if uploaded is None or not uploaded.filename:
                surface = build_error_recovery_surface(
                    error_code="MISSING_PDF_FILE",
                    message="No PDF file was provided in the upload request.",
                    recovery="Select a valid .pdf resume file and retry.",
                )
                metrics, _ = _run_context_compaction(session_id, state)
                return jsonify(
                    {
                        "session_id": session_id,
                        "reply": "Please attach a valid PDF file.",
                        "surfaces": [surface.model_dump()],
                        "context_metrics": metrics,
                        "trace_id": trace_id,
                    }
                ), 400

            raw_bytes = uploaded.read()
            valid, err = guardrail_plugin.validate_pdf_upload(uploaded.filename, raw_bytes)
            if not valid:
                surface = build_error_recovery_surface(
                    error_code="INVALID_PDF_UPLOAD",
                    message=err or "Uploaded file failed PDF security validation.",
                    recovery="Upload a standard, non-corrupt .pdf file under 5 MB.",
                )
                metrics, _ = _run_context_compaction(session_id, state)
                return jsonify(
                    {
                        "session_id": session_id,
                        "reply": f"Upload rejected: {err}",
                        "surfaces": [surface.model_dump()],
                        "context_metrics": metrics,
                        "trace_id": trace_id,
                    }
                ), 400

            user_text = f"Uploaded PDF: {uploaded.filename}. Goals: {revision_goals}".strip()
            recalled = memory_consolidator.recall(user_id="web_user", query=user_text, limit=3)
            state["recalled_memories"] = recalled

            pdf_base64 = base64.b64encode(raw_bytes).decode("ascii")
            parse_res = _invoke_a2a_agent(
                cfg,
                "pdf_parser",
                {
                    "pdf_base64": pdf_base64,
                    "filename": uploaded.filename,
                    "revision_goals": revision_goals,
                },
                intent_plugin,
            )

            surfaces: list[dict[str, Any]] = []
            if parse_res.get("status") != "success":
                surfaces.append(
                    build_error_recovery_surface(
                        error_code=parse_res.get("error_code", "PDF_PARSE_ERROR"),
                        message=parse_res.get("error_message", "Could not parse PDF."),
                        recovery=parse_res.get("recovery_instructions", "Upload a text-based PDF resume."),
                    ).model_dump()
                )
                metrics, _ = _run_context_compaction(session_id, state)
                return jsonify(
                    {
                        "session_id": session_id,
                        "reply": "Could not parse the uploaded PDF.",
                        "surfaces": surfaces,
                        "context_metrics": metrics,
                        "trace_id": trace_id,
                    }
                ), 400

            parsed_data = parse_res["data"]
            parsed_data["source_filename"] = uploaded.filename
            surfaces.append(build_pdf_revision_surface(parsed_data).model_dump())

            if job_title:
                job_res = _invoke_a2a_agent(
                    cfg,
                    "job_description",
                    {"job_title": job_title, "company": company, "job_description_text": revision_goals},
                    intent_plugin,
                )
                if job_res.get("status") == "success":
                    state["job_research"] = job_res["data"]
                    state["target_keywords"] = list(job_res["data"].get("ats_keywords", []))
                    surfaces.append(build_job_research_surface(job_res["data"]).model_dump())

            extracted_profile = parsed_data.get("extracted_profile", {})
            tailored = _tailor_profile_with_keywords(
                extracted_profile,
                state.get("job_research"),
                revision_notes=revision_goals,
            )
            state["draft_profile"] = tailored
            render_res = render_jake_resume_latex(json.dumps(tailored))
            latex_src = render_res.get("data", {}).get("latex_source", "")
            self_eval = guardrail_plugin.evaluate_resume_quality(
                latex_source=latex_src,
                target_keywords=state.get("target_keywords", []),
                profile_name=tailored.get("full_name", "Candidate"),
            )
            gate = hitl_manager.create_gate(
                session_id=session_id,
                action="approve_resume_compilation",
                payload={"profile": tailored, "latex_source": latex_src, "self_eval": self_eval.model_dump()},
                summary=f"Approve revised resume from {uploaded.filename} before PDF compilation.",
            )
            surfaces.append(
                build_hitl_approval_surface(tailored, self_eval.model_dump(), gate["gate_id"]).model_dump()
            )

            reply = (
                f"Parsed **{uploaded.filename}** ({parsed_data.get('page_count', 1)} page(s)) via the A2A PDF Parser Agent "
                f"and prepared a tailored revision (ATS self-eval: {self_eval.ats_score}/100). "
                "Review the approval card and click **Approve & Compile PDF** to generate your updated LaTeX PDF."
            )
            session_store.update_state(session_id, state)
            session_store.append_turn(session_id, "user", user_text)
            session_store.append_turn(session_id, "assistant", reply)
            memory_consolidator.schedule_consolidation(
                session_id=session_id,
                user_id="web_user",
                turn_text=f"Uploaded resume {uploaded.filename} with revision goals: {revision_goals}",
                extracted_facts={"uploaded_resume": uploaded.filename},
            )
            metrics, compaction_surfaces = _run_context_compaction(session_id, state)
            return jsonify(
                {
                    "session_id": session_id,
                    "reply": reply,
                    "surfaces": compaction_surfaces + surfaces,
                    "context_metrics": metrics,
                    "trace_id": trace_id,
                }
            )

    @app.post("/api/a2ui/action")
    def api_a2ui_action():
        data = request.get_json(silent=True) or {}
        session_id, sess = _get_or_create_session(data.get("session_id"))
        state = dict(sess.get("state") or {})
        action = str(data.get("action", "")).strip()
        gate_id = str(data.get("gate_id", "")).strip()
        payload = data.get("payload") or {}

        with tracer.start_as_current_span(f"a2ui.action.{action}") as span:
            span.set_attribute("session.id", session_id)
            span.set_attribute("a2ui.action", action)
            trace_id = _current_trace_id()
            surfaces: list[dict[str, Any]] = []

            if action == "confirm_profile":
                _, err_resp = _validate_pending_gate(
                    gate_id=gate_id,
                    session_id=session_id,
                    state=state,
                    action=action,
                    recovery_hint="Run candidate profile research again to generate a valid confirmation gate.",
                    trace_id=trace_id,
                )
                if err_resp is not None:
                    return err_resp
                hitl_manager.resolve_gate(gate_id, approved=True, feedback="User confirmed public profile.")
                draft = state.get("draft_profile")
                if not draft and state.get("candidate_profile"):
                    draft = state["candidate_profile"].get("inferred_profile")
                if not draft:
                    surfaces.append(
                        build_error_recovery_surface(
                            error_code="NO_DRAFT_PROFILE",
                            message="No candidate profile found in session state.",
                            recovery="Search for a candidate name or upload a PDF resume first.",
                        ).model_dump()
                    )
                    metrics, _ = _run_context_compaction(session_id, state)
                    return jsonify(
                        {
                            "session_id": session_id,
                            "reply": "No candidate profile found to confirm.",
                            "surfaces": surfaces,
                            "context_metrics": metrics,
                            "trace_id": trace_id,
                        }
                    ), 400

                render_res = render_jake_resume_latex(json.dumps(draft))
                latex_src = render_res.get("data", {}).get("latex_source", "")
                self_eval = guardrail_plugin.evaluate_resume_quality(
                    latex_source=latex_src,
                    target_keywords=state.get("target_keywords", []),
                    profile_name=draft.get("full_name", "Candidate"),
                )
                compile_gate = hitl_manager.create_gate(
                    session_id=session_id,
                    action="approve_resume_compilation",
                    payload={"profile": draft, "latex_source": latex_src, "self_eval": self_eval.model_dump()},
                    summary="Final human confirmation before running LaTeX sequential pipeline.",
                )
                surfaces.append(
                    build_hitl_approval_surface(draft, self_eval.model_dump(), compile_gate["gate_id"]).model_dump()
                )
                reply = (
                    f"Profile confirmed! Pre-flight ATS self-evaluation scored **{self_eval.ats_score}/100**. "
                    "Click **Approve & Compile PDF** to run the A2A LaTeX Sequential Pipeline."
                )

            elif action == "approve_compile":
                _, err_resp = _validate_pending_gate(
                    gate_id=gate_id,
                    session_id=session_id,
                    state=state,
                    action=action,
                    recovery_hint="Generate a resume draft first to create a valid HITL approval gate.",
                    trace_id=trace_id,
                )
                if err_resp is not None:
                    return err_resp
                gate = hitl_manager.resolve_gate(gate_id, approved=True, feedback="Approved for PDF compilation.")
                gate_payload = (gate or {}).get("payload", {})
                profile = gate_payload.get("profile") or state.get("draft_profile")
                latex_source = gate_payload.get("latex_source", "")
                self_eval_dict = gate_payload.get("self_eval")

                if not profile and not latex_source:
                    surfaces.append(
                        build_error_recovery_surface(
                            error_code="NO_PROFILE_TO_COMPILE",
                            message="No approved resume draft is available to compile.",
                            recovery="Research a candidate or upload a PDF first.",
                        ).model_dump()
                    )
                    metrics, _ = _run_context_compaction(session_id, state)
                    return jsonify(
                        {
                            "session_id": session_id,
                            "reply": "No resume draft found to compile.",
                            "surfaces": surfaces,
                            "context_metrics": metrics,
                            "trace_id": trace_id,
                        }
                    ), 400

                # Run the Sequential LaTeX Pipeline via A2A!
                compile_res = _invoke_a2a_agent(
                    cfg,
                    "latex_pipeline",
                    {
                        "profile": profile,
                        "latex_source": latex_source,
                        "output_name": (profile or {}).get("full_name", "resume").lower().replace(" ", "_"),
                    },
                    intent_plugin,
                )
                if compile_res.get("status") != "success":
                    surfaces.append(
                        build_error_recovery_surface(
                            error_code=compile_res.get("error_code", "LATEX_COMPILE_ERROR"),
                            message=compile_res.get("error_message", "LaTeX compilation failed."),
                            recovery=compile_res.get("recovery_instructions", "Check LaTeX syntax and retry."),
                        ).model_dump()
                    )
                    reply = "LaTeX compilation encountered an error. See the recovery card for details."
                else:
                    compile_data = compile_res["data"]
                    if not self_eval_dict:
                        self_eval_dict = guardrail_plugin.evaluate_resume_quality(
                            latex_source=compile_data.get("latex_source", ""),
                            target_keywords=state.get("target_keywords", []),
                            profile_name=(profile or {}).get("full_name", "Candidate"),
                        ).model_dump()
                    surfaces.append(
                        build_compiled_resume_surface(compile_data, self_eval_dict).model_dump()
                    )
                    reply = (
                        f"Compiled your Jake Gutierrez LaTeX resume into a **{compile_data.get('page_count', 1)}-page PDF**! "
                        "Preview it inline or download the `.pdf` and `.tex` files below."
                    )

            elif action == "request_revision":
                if gate_id:
                    _, gate_err = _validate_pending_gate(session_id, gate_id)
                    if gate_err is not None:
                        metrics, _ = _run_context_compaction(session_id, state)
                        return jsonify(
                            {
                                "session_id": session_id,
                                "reply": gate_err.data.get("message", "Invalid HITL gate."),
                                "surfaces": [gate_err.model_dump()],
                                "context_metrics": metrics,
                                "trace_id": trace_id,
                            }
                        ), 400
                    revision_feedback = str(
                        payload.get("feedback")
                        or payload.get("revision_notes")
                        or "User requested revisions."
                    )
                    hitl_manager.resolve_gate(
                        gate_id,
                        approved=False,
                        feedback=revision_feedback,
                    )
                reply = (
                    "Revision requested — describe the changes you want in the prompt box "
                    "(e.g., highlight Kubernetes, shorten bullets, add a project) and submit."
                )

            else:
                surfaces.append(
                    build_error_recovery_surface(
                        error_code="UNSUPPORTED_A2UI_ACTION",
                        message=f"Action '{action}' is not recognized.",
                        recovery="Use confirm_profile, approve_compile, or request_revision.",
                    ).model_dump()
                )
                reply = f"Unsupported A2UI action: {action}"

            session_store.append_turn(session_id, "user", f"[A2UI Action] {action}")
            session_store.append_turn(session_id, "assistant", reply)
            session_store.update_state(session_id, state)
            metrics, compaction_surfaces = _run_context_compaction(session_id, state)
            return jsonify(
                {
                    "session_id": session_id,
                    "reply": reply,
                    "surfaces": compaction_surfaces + surfaces,
                    "context_metrics": metrics,
                    "trace_id": trace_id,
                }
            )

    return app
