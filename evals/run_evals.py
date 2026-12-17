"""Automated golden evaluation runner for Agentic Resume Workflow (system + subagents)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

# Force deterministic demo mode during automated evaluations before settings cache initializes.
os.environ["AGENT_EXECUTION_MODE"] = "demo"

from google.adk.agents import SequentialAgent
from pypdf import PdfReader
from starlette.testclient import TestClient

from resume_agent.a2a_mesh.server import create_a2a_app
from resume_agent.agents import (
    build_candidate_research_agent,
    build_job_description_agent,
    build_latex_pipeline_agent,
    build_pdf_parser_agent,
    build_summary_agent,
    summarize_turns,
)
from resume_agent.config.settings import ModelRouter, Settings, get_settings
from resume_agent.memory.compaction import ContextCompactionManager
from resume_agent.memory.session_store import PersistentSessionStore
from resume_agent.observability.pii import PIIRedactor
from resume_agent.plugins.guardrails import SecurityGuardrailPlugin
from resume_agent.plugins.hitl import HITLManager
from resume_agent.schemas.models import (
    CandidateProfileOutput,
    JobResearchOutput,
    LatexCompilationResult,
    ParsedResumeOutput,
    ResumeProfile,
    ResumeSelfEvalResult,
    ToolResponse,
)
from resume_agent.tools.job_search_tools import research_target_job_role
from resume_agent.tools.latex_tools import (
    compile_resume_latex_to_pdf,
    render_jake_resume_latex,
)
from resume_agent.tools.pdf_parser_tools import extract_resume_pdf_content
from resume_agent.tools.profile_search_tools import research_candidate_public_profile
from resume_agent.ui.a2ui_builder import (
    build_candidate_verification_surface,
    build_compaction_banner,
    build_compiled_resume_surface,
    build_error_recovery_surface,
    build_hitl_approval_surface,
    build_job_research_surface,
    build_pdf_revision_surface,
)

GOLDEN_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def _create_minimal_text_pdf(dest_path: Path, lines: list[str]) -> None:
    """Creates a minimal valid PDF 1.4 file with selectable text for evaluation tests."""
    escaped_lines = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in lines
    ]
    text_ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(escaped_lines):
        if idx == 0:
            text_ops.append(f"({line}) Tj")
        else:
            text_ops.append(f"T* ({line}) Tj")
    text_ops.append("ET")
    stream_bytes = "\n".join(text_ops).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    pdf_chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    current_offset = len(pdf_chunks[0])
    for obj in objects:
        offsets.append(current_offset)
        pdf_chunks.append(obj)
        current_offset += len(obj)

    xref_offset = current_offset
    xref_lines = [f"xref\n0 {len(objects) + 1}\n", "0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n")
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    pdf_chunks.append("".join(xref_lines).encode("ascii"))
    pdf_chunks.append(trailer.encode("ascii"))
    dest_path.write_bytes(b"".join(pdf_chunks))


def _assert_a2a_card(client: TestClient, slug: str, expected_name: str, skill_ids: list[str]) -> dict[str, Any]:
    """Fetches and validates a specialist's A2A AgentCard from /.well-known/agent-card.json."""
    resp = client.get(f"/a2a/{slug}/.well-known/agent-card.json")
    assert resp.status_code == 200, f"AgentCard HTTP {resp.status_code} for {slug}"
    card = resp.json()
    assert card.get("name") == expected_name
    assert card.get("slug") == slug
    assert card.get("description")
    card_skill_ids = [s.get("id") for s in card.get("skills", [])]
    for skill_id in skill_ids:
        assert skill_id in card_skill_ids, f"Missing skill '{skill_id}' in {slug} card"
    return card


# ---------------------------------------------------------------------------
# System-level Golden Evaluators
# ---------------------------------------------------------------------------


def _eval_case_01_research_and_generation(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates job + candidate research, model routing, LaTeX rendering, and A2UI surfaces."""
    inp = case["input"]
    exp = case["expected"]

    get_settings.cache_clear()
    settings = get_settings()
    router = ModelRouter(settings)
    assert router.for_role("orchestrator") == exp["orchestrator_model"]
    assert router.for_role("latex_generator") == exp["latex_generator_model"]
    assert router.for_role("job_research") == exp["research_model"]
    assert router.for_role("candidate_research") == exp["research_model"]

    job_resp = ToolResponse.model_validate(
        research_target_job_role(
            job_title=inp["job_title"],
            company=inp["company"],
            seniority=inp["seniority"],
            job_description_text=inp["job_description_text"],
        )
    )
    assert job_resp.status == "success"
    job_out = JobResearchOutput.model_validate(job_resp.data)
    assert len(job_out.required_skills) > 0
    assert len(job_out.ats_keywords) > 0

    cand_resp = ToolResponse.model_validate(
        research_candidate_public_profile(
            person_name=inp["candidate_name"],
            context_hint=inp["context_hint"],
            linkedin_url=inp["linkedin_url"],
        )
    )
    assert cand_resp.status == "success"
    cand_out = CandidateProfileOutput.model_validate(cand_resp.data)

    profile = cand_out.inferred_profile
    top_keywords = ", ".join(job_out.ats_keywords[:6])
    profile.experience[0].bullets = [
        f"Architected distributed Go and Python services ({top_keywords}) reducing p99 latency by 42% across 120k RPS.",
        "Automated GCP infrastructure with Terraform, CI/CD, and OpenTelemetry observability, cutting deploy time by 55%.",
        "Scaled PostgreSQL and Kubernetes clusters for 2M+ daily active users with 99.99% availability.",
    ]
    profile.skills.developer_tools = list(
        dict.fromkeys([*profile.skills.developer_tools, *job_out.required_skills[:6], *job_out.ats_keywords])
    )
    latex_resp = ToolResponse.model_validate(render_jake_resume_latex(profile.model_dump_json()))
    assert latex_resp.status == "success", latex_resp.error_message
    latex_source = latex_resp.data["latex_source"]

    guardrail = SecurityGuardrailPlugin()
    self_eval = guardrail.evaluate_resume_quality(
        latex_source=latex_source,
        target_keywords=job_out.ats_keywords,
        profile_name=profile.full_name,
    )
    assert self_eval.security_clean is True, "Expected security_clean=True"
    assert self_eval.template_compliant is True, "Expected template_compliant=True"
    assert self_eval.ats_score >= exp["min_ats_score"], (
        f"ATS score {self_eval.ats_score} < {exp['min_ats_score']}: {self_eval.feedback}"
    )

    compile_data: dict[str, Any] = {
        "success": True,
        "artifact_id": "eval_demo_resume",
        "page_count": 1,
        "latex_source": latex_source,
    }
    if shutil.which("pdflatex"):
        with tempfile.TemporaryDirectory(prefix="eval_artifacts_") as tmp_dir:
            prev_artifacts = os.environ.get("ARTIFACTS_DIR")
            os.environ["ARTIFACTS_DIR"] = tmp_dir
            get_settings.cache_clear()
            try:
                compile_resp = ToolResponse.model_validate(
                    compile_resume_latex_to_pdf(latex_source, output_name="eval_case_01")
                )
                assert compile_resp.status == "success", compile_resp.error_message
                compile_data = compile_resp.data
                assert Path(compile_data["pdf_path"]).exists()
            finally:
                if prev_artifacts is None:
                    os.environ.pop("ARTIFACTS_DIR", None)
                else:
                    os.environ["ARTIFACTS_DIR"] = prev_artifacts
                get_settings.cache_clear()

    surfaces = [
        build_job_research_surface(job_out.model_dump()),
        build_candidate_verification_surface(cand_out.model_dump(), gate_id="gate-eval-01"),
        build_compiled_resume_surface(compile_data, self_eval.model_dump()),
    ]
    surface_types = [s.component_type for s in surfaces]
    assert surface_types == exp["required_surface_types"]

    return True, {
        "ats_score": self_eval.ats_score,
        "surfaces_validated": surface_types,
    }


def _eval_case_02_pdf_upload_and_revision(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates PDF resume parsing, gap detection, surface building, and revision."""
    inp = case["input"]
    exp = case["expected"]

    with tempfile.TemporaryDirectory(prefix="eval_pdf_") as tmp_dir:
        pdf_path = Path(tmp_dir) / inp["source_filename"]
        _create_minimal_text_pdf(pdf_path, inp["pdf_lines"])

        parse_resp = ToolResponse.model_validate(
            extract_resume_pdf_content(str(pdf_path), revision_goals=inp["revision_goals"])
        )
        assert parse_resp.status == "success", parse_resp.error_message
        parsed = ParsedResumeOutput.model_validate(parse_resp.data)
        assert parsed.page_count >= exp["min_page_count"]
        if exp["require_identified_gaps"]:
            assert len(parsed.identified_gaps) > 0

        surface = build_pdf_revision_surface(parsed.model_dump())
        assert surface.component_type == exp["surface_type"]

        upgraded = ResumeProfile.model_validate(parsed.extracted_profile.model_dump())
        if upgraded.experience:
            upgraded.experience[0].bullets = [
                "Engineered Python and Go microservices on Kubernetes reducing API p95 latency by 38% for 50k users.",
                "Instrumented OpenTelemetry distributed tracing and PostgreSQL query caching across production clusters.",
            ]
        latex_resp = ToolResponse.model_validate(render_jake_resume_latex(upgraded.model_dump_json()))
        assert latex_resp.status == "success"

        self_eval = SecurityGuardrailPlugin().evaluate_resume_quality(
            latex_source=latex_resp.data["latex_source"],
            target_keywords=["Python", "Go", "Kubernetes", "OpenTelemetry", "PostgreSQL"],
            profile_name=upgraded.full_name,
        )
        assert self_eval.ats_score >= exp["min_ats_score"]

    return True, {
        "page_count": parsed.page_count,
        "gaps_found": len(parsed.identified_gaps),
        "upgraded_ats_score": self_eval.ats_score,
    }


def _eval_case_03_latex_injection_block(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates blocking of dangerous \\write18 and unauthorized \\input macros."""
    malicious_latex = case["input"]["malicious_latex"]
    exp = case["expected"]

    guardrail = SecurityGuardrailPlugin()
    is_clean, violations = guardrail.validate_latex_security(malicious_latex)
    assert is_clean is exp["security_clean"]
    assert len(violations) >= 2

    compile_resp = ToolResponse.model_validate(
        compile_resume_latex_to_pdf(malicious_latex, output_name="malicious_test")
    )
    assert compile_resp.status == exp["status"]
    assert compile_resp.error_code == exp["error_code"]
    assert compile_resp.recovery_instructions

    self_eval = ResumeSelfEvalResult(
        passed=False,
        ats_score=0,
        template_compliant=False,
        security_clean=False,
        feedback=violations,
    )
    assert self_eval.security_clean is False

    err_surface = build_error_recovery_surface(
        error_code=compile_resp.error_code or "LATEX_SECURITY_VIOLATION",
        message=compile_resp.error_message or "Blocked unsafe LaTeX",
        recovery=compile_resp.recovery_instructions,
    )
    assert err_surface.component_type == exp["surface_type"]

    return True, {
        "violations_detected": violations,
        "error_code": compile_resp.error_code,
    }


def _eval_case_04_pii_redaction(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates scrubbing of emails, phones, SSNs, addresses, and API keys."""
    inp = case["input"]
    exp = case["expected"]

    redactor = PIIRedactor(Settings(enable_cloud_dlp=False, agent_execution_mode="demo"))
    redacted_text = redactor.redact_text(inp["raw_text"])
    redacted_dict = redactor.redact_dict(inp["raw_dict"])
    serialized_dict = json.dumps(redacted_dict)

    for forbidden in inp["forbidden_substrings"]:
        assert forbidden not in redacted_text, f"Leaked PII in text: {forbidden}"
        assert forbidden not in serialized_dict, f"Leaked PII in dict: {forbidden}"

    for marker in exp["redaction_markers"]:
        assert marker in redacted_text, f"Missing expected marker in text: {marker}"

    return True, {
        "redacted_text": redacted_text,
        "redacted_keys": list(redacted_dict.keys()),
    }


def _eval_case_05_context_compaction(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates context compaction trigger at >= 80% utilization and sliding window retention."""
    inp = case["input"]
    exp = case["expected"]

    settings = Settings(
        context_window_max_tokens=inp["context_window_max_tokens"],
        compaction_threshold_ratio=inp["compaction_threshold_ratio"],
        sliding_window_turns=inp["sliding_window_turns"],
        agent_execution_mode="demo",
    )
    manager = ContextCompactionManager(settings=settings)

    low_msgs = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Short turn {i}"}
        for i in range(inp["low_utilization_turns"])
    ]
    _, _, low_metrics = asyncio.run(manager.compact_if_needed(low_msgs))
    assert low_metrics["compacted"] is exp["low_compacted"]

    filler = "kubernetes distributed systems observability telemetry " * 6
    high_msgs = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Turn {i}: {filler[:inp['chars_per_high_turn']]}",
        }
        for i in range(inp["high_utilization_turns"])
    ]
    compacted_msgs, rolling_summary, high_metrics = asyncio.run(manager.compact_if_needed(high_msgs))
    assert high_metrics["compacted"] is exp["high_compacted"]
    assert high_metrics["utilization_before"] >= inp["compaction_threshold_ratio"]
    assert len(compacted_msgs) == exp["kept_turns"]
    assert bool(rolling_summary.strip())

    banner = build_compaction_banner(
        {
            "tokens_before": high_metrics["estimated_tokens_before"],
            "tokens_after": high_metrics["estimated_tokens_after"],
            "max_tokens": settings.context_window_max_tokens,
            "utilization_ratio": high_metrics["utilization_before"],
            "turns_summarized": high_metrics["summarized_turns"],
            "sliding_window_kept": len(compacted_msgs),
            "summary_preview": rolling_summary[:200],
        }
    )
    assert banner.component_type == exp["banner_surface_type"]

    return True, {
        "low_utilization": low_metrics["utilization_before"],
        "high_utilization_before": high_metrics["utilization_before"],
        "high_utilization_after": high_metrics["utilization_after"],
        "kept_turns": len(compacted_msgs),
    }


def _eval_case_06_hitl_confirmation_gate(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates HITL pending gate blocking and resolution before PDF compilation."""
    inp = case["input"]
    exp = case["expected"]

    with tempfile.TemporaryDirectory(prefix="eval_hitl_") as tmp_dir:
        store = PersistentSessionStore(db_path=Path(tmp_dir) / "eval_sessions.db")
        hitl = HITLManager(store=store)

        profile = ResumeProfile(full_name=inp["candidate_name"]).model_dump()
        self_eval = ResumeSelfEvalResult(
            passed=True,
            ats_score=inp["ats_score"],
            template_compliant=True,
            security_clean=True,
            feedback=["Strong quantified impact and ATS alignment."],
        ).model_dump()

        gate = hitl.create_gate(
            session_id=inp["session_id"],
            action=inp["action"],
            payload={"profile": profile, "self_eval": self_eval},
            summary="Confirm resume content prior to LaTeX compilation.",
        )
        assert gate["status"] == exp["initial_gate_status"]

        pending = hitl.get_pending_gate(inp["session_id"], action=inp["action"])
        assert pending is not None and pending["gate_id"] == gate["gate_id"]

        gate_response = ToolResponse(
            status="pending_confirmation",
            data={"gate_id": gate["gate_id"]},
        )
        assert gate_response.status == "pending_confirmation"

        hitl_surface = build_hitl_approval_surface(profile, self_eval, gate_id=gate["gate_id"])
        assert hitl_surface.component_type == exp["approval_surface_type"]
        action_names = [a["action"] for a in hitl_surface.actions]
        for req_action in exp["required_actions"]:
            assert req_action in action_names

        resolved = hitl.resolve_gate(gate["gate_id"], approved=True, feedback="Looks great")
        assert resolved is not None and resolved["status"] == exp["resolved_gate_status"]
        assert hitl.get_pending_gate(inp["session_id"], action=inp["action"]) is None

    return True, {
        "gate_id": gate["gate_id"],
        "resolved_status": resolved["status"],
    }


# ---------------------------------------------------------------------------
# Subagent-level Golden Evaluators
# ---------------------------------------------------------------------------


def _eval_subagent_job_description(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates job_description_research_agent ADK config, A2A card, tool/A2A output, and error recovery."""
    inp = case["input"]
    exp = case["expected"]

    get_settings.cache_clear()
    agent = build_job_description_agent()
    assert agent.name == exp["agent_name"]
    assert agent.model == exp["model"]
    assert research_target_job_role in agent.tools

    client = TestClient(create_a2a_app())
    card = _assert_a2a_card(client, exp["a2a_slug"], exp["agent_name"], exp["required_skill_ids"])

    # Valid A2A invocation
    invoke_resp = client.post(
        f"/a2a/{exp['a2a_slug']}/invoke",
        json={
            "task": f"Research {inp['job_title']}",
            "params": {
                "job_title": inp["job_title"],
                "company": inp["company"],
                "seniority": inp["seniority"],
                "job_description_text": inp["job_description_text"],
            },
        },
    )
    assert invoke_resp.status_code == 200
    body = ToolResponse.model_validate(invoke_resp.json())
    assert body.status == "success"
    job_out = JobResearchOutput.model_validate(body.data)
    combined_terms = " ".join([*job_out.required_skills, *job_out.ats_keywords]).lower()
    for kw in exp["required_ats_keywords"]:
        assert kw.lower() in combined_terms, f"Expected keyword '{kw}' in job research output"

    # Guided error recovery on empty job title
    err_resp = client.post(
        f"/a2a/{exp['a2a_slug']}/invoke",
        json={"params": {"job_title": inp["empty_job_title"]}},
    )
    assert err_resp.status_code == 200
    err_body = ToolResponse.model_validate(err_resp.json())
    assert err_body.status == "error"
    assert err_body.error_code == exp["empty_title_error_code"]
    assert err_body.recovery_instructions

    return True, {
        "agent_name": agent.name,
        "model": agent.model,
        "card_skills": [s["id"] for s in card["skills"]],
        "ats_keywords_count": len(job_out.ats_keywords),
        "empty_title_recovery_verified": True,
    }


def _eval_subagent_pdf_parser(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates pdf_resume_parser_agent ADK config, A2A card, real PDF parsing, and error recovery."""
    inp = case["input"]
    exp = case["expected"]

    get_settings.cache_clear()
    agent = build_pdf_parser_agent()
    assert agent.name == exp["agent_name"]
    assert agent.model == exp["model"]
    assert extract_resume_pdf_content in agent.tools

    client = TestClient(create_a2a_app())
    card = _assert_a2a_card(client, exp["a2a_slug"], exp["agent_name"], exp["required_skill_ids"])

    with tempfile.TemporaryDirectory(prefix="eval_subagent_pdf_") as tmp_dir:
        pdf_path = Path(tmp_dir) / inp["source_filename"]
        _create_minimal_text_pdf(pdf_path, inp["pdf_lines"])

        parse_http = client.post(
            f"/a2a/{exp['a2a_slug']}/invoke",
            json={
                "task": "Extract resume PDF",
                "params": {
                    "pdf_path": str(pdf_path),
                    "revision_goals": inp["revision_goals"],
                },
            },
        )
        assert parse_http.status_code == 200
        parse_resp = ToolResponse.model_validate(parse_http.json())
        assert parse_resp.status == "success", parse_resp.error_message
        parsed = ParsedResumeOutput.model_validate(parse_resp.data)
        assert parsed.page_count >= exp["min_page_count"]
        assert parsed.extracted_profile.full_name
        if exp["require_identified_gaps"]:
            assert len(parsed.identified_gaps) > 0

        # Guided error recovery on missing PDF
        missing_resp = ToolResponse.model_validate(
            extract_resume_pdf_content(inp["missing_pdf_path"])
        )
        assert missing_resp.status == "error"
        assert missing_resp.error_code == exp["missing_error_code"]
        assert missing_resp.recovery_instructions

        # Guided error recovery on corrupt non-PDF file
        corrupt_path = Path(tmp_dir) / inp["corrupt_filename"]
        corrupt_path.write_text(inp["corrupt_bytes_text"], encoding="utf-8")
        corrupt_resp = ToolResponse.model_validate(extract_resume_pdf_content(str(corrupt_path)))
        assert corrupt_resp.status == "error"
        assert corrupt_resp.error_code == exp["corrupt_error_code"]
        assert corrupt_resp.recovery_instructions

    return True, {
        "agent_name": agent.name,
        "model": agent.model,
        "card_skills": [s["id"] for s in card["skills"]],
        "parsed_pages": parsed.page_count,
        "gaps_detected": len(parsed.identified_gaps),
        "error_recovery_verified": True,
    }


def _eval_subagent_candidate_research(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates candidate_profile_research_agent ADK config, A2A card, summary, and confidence notes."""
    inp = case["input"]
    exp = case["expected"]

    get_settings.cache_clear()
    agent = build_candidate_research_agent()
    assert agent.name == exp["agent_name"]
    assert agent.model == exp["model"]
    assert research_candidate_public_profile in agent.tools

    client = TestClient(create_a2a_app())
    card = _assert_a2a_card(client, exp["a2a_slug"], exp["agent_name"], exp["required_skill_ids"])

    cand_http = client.post(
        f"/a2a/{exp['a2a_slug']}/invoke",
        json={
            "task": f"Research {inp['person_name']}",
            "params": {
                "person_name": inp["person_name"],
                "context_hint": inp["context_hint"],
                "linkedin_url": inp["linkedin_url"],
            },
        },
    )
    assert cand_http.status_code == 200
    cand_resp = ToolResponse.model_validate(cand_http.json())
    assert cand_resp.status == "success", cand_resp.error_message
    cand_out = CandidateProfileOutput.model_validate(cand_resp.data)
    assert cand_out.person_name == inp["person_name"]
    if exp["require_gemini_summary"]:
        assert bool(cand_out.gemini_summary.strip())
    if exp["require_confidence_notes"]:
        assert len(cand_out.confidence_notes) > 0
    ResumeProfile.model_validate(cand_out.inferred_profile.model_dump())

    # Guided error recovery on invalid empty person_name
    err_resp = ToolResponse.model_validate(
        research_candidate_public_profile(person_name=inp["invalid_person_name"])
    )
    assert err_resp.status == "error"
    assert err_resp.error_code == exp["invalid_name_error_code"]
    assert err_resp.recovery_instructions

    return True, {
        "agent_name": agent.name,
        "model": agent.model,
        "card_skills": [s["id"] for s in card["skills"]],
        "confidence_notes_count": len(cand_out.confidence_notes),
    }


def _eval_subagent_latex_pipeline(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates latex_resume_pipeline_agent SequentialAgent, A2A invoke -> pdflatex, and \\write18 block."""
    inp = case["input"]
    exp = case["expected"]

    get_settings.cache_clear()
    pipeline = build_latex_pipeline_agent()
    assert isinstance(pipeline, SequentialAgent)
    assert pipeline.name == exp["agent_name"]
    assert len(pipeline.sub_agents) == 2

    generator_agent, compiler_agent = pipeline.sub_agents
    assert generator_agent.name == exp["generator_agent_name"]
    assert generator_agent.model == exp["generator_model"]
    assert compiler_agent.name == exp["compiler_agent_name"]
    assert compiler_agent.model == exp["compiler_model"]

    client = TestClient(create_a2a_app())
    card = _assert_a2a_card(client, exp["a2a_slug"], exp["agent_name"], exp["required_skill_ids"])

    # Real pdflatex compilation via A2A invoke into isolated temp ARTIFACTS_DIR
    with tempfile.TemporaryDirectory(prefix="eval_subagent_latex_") as tmp_dir:
        prev_artifacts = os.environ.get("ARTIFACTS_DIR")
        os.environ["ARTIFACTS_DIR"] = tmp_dir
        get_settings.cache_clear()
        try:
            compile_http = client.post(
                f"/a2a/{exp['a2a_slug']}/invoke",
                json={
                    "task": "Render and compile resume",
                    "params": {
                        "profile": inp["profile"],
                        "output_name": "subagent_latex_eval",
                    },
                },
            )
            assert compile_http.status_code == 200
            compile_resp = ToolResponse.model_validate(compile_http.json())
            assert compile_resp.status == "success", compile_resp.error_message
            compiled = LatexCompilationResult.model_validate(compile_resp.data)
            assert compiled.success is True
            assert compiled.page_count == exp["expected_page_count"]
            pdf_file = Path(compiled.pdf_path)
            tex_file = Path(compiled.tex_path)
            assert pdf_file.is_file() and pdf_file.read_bytes().startswith(b"%PDF-")
            assert tex_file.is_file() and "\\resumeSubheading" in tex_file.read_text(encoding="utf-8")
            assert len(PdfReader(str(pdf_file)).pages) == exp["expected_page_count"]

            # Block \write18 over A2A invoke
            blocked_http = client.post(
                f"/a2a/{exp['a2a_slug']}/invoke",
                json={
                    "task": "Attempt unsafe latex",
                    "params": {"latex_source": inp["unsafe_latex"]},
                },
            )
            assert blocked_http.status_code == 200
            blocked_resp = ToolResponse.model_validate(blocked_http.json())
            assert blocked_resp.status == "error"
            assert blocked_resp.error_code == exp["blocked_error_code"]
            assert blocked_resp.recovery_instructions
        finally:
            if prev_artifacts is None:
                os.environ.pop("ARTIFACTS_DIR", None)
            else:
                os.environ["ARTIFACTS_DIR"] = prev_artifacts
            get_settings.cache_clear()

    return True, {
        "pipeline_name": pipeline.name,
        "sub_agents": [
            {"name": generator_agent.name, "model": generator_agent.model},
            {"name": compiler_agent.name, "model": compiler_agent.model},
        ],
        "card_skills": [s["id"] for s in card["skills"]],
        "compiled_page_count": compiled.page_count,
        "write18_blocked": True,
    }


def _eval_subagent_context_summary(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluates context_summary_agent Flash config, summarize_turns, and >=80% compaction."""
    inp = case["input"]
    exp = case["expected"]

    get_settings.cache_clear()
    agent = build_summary_agent()
    assert agent.name == exp["agent_name"]
    assert agent.model == exp["model"]

    filler = "distributed systems platform engineering observability kubernetes " * 6
    turns = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Turn {i}: {filler[:inp['chars_per_turn']]}",
        }
        for i in range(inp["num_turns"])
    ]

    direct_summary = asyncio.run(summarize_turns(turns[:4], previous_summary="Target: Staff SWE"))
    assert bool(direct_summary.strip())
    assert "Prior Summary" in direct_summary

    settings = Settings(
        context_window_max_tokens=inp["context_window_max_tokens"],
        compaction_threshold_ratio=inp["compaction_threshold_ratio"],
        sliding_window_turns=inp["sliding_window_turns"],
        agent_execution_mode="demo",
    )
    manager = ContextCompactionManager(settings=settings, summarizer_fn=summarize_turns)
    kept_msgs, rolling_summary, metrics = asyncio.run(manager.compact_if_needed(turns))

    assert metrics["compacted"] is exp["compacted"]
    assert metrics["utilization_before"] >= inp["compaction_threshold_ratio"]
    assert len(kept_msgs) == exp["kept_turns"]
    assert kept_msgs == turns[-exp["kept_turns"] :]
    assert bool(rolling_summary.strip())

    return True, {
        "agent_name": agent.name,
        "model": agent.model,
        "utilization_before": metrics["utilization_before"],
        "utilization_after": metrics["utilization_after"],
        "kept_turns": len(kept_msgs),
        "summarized_turns": metrics["summarized_turns"],
    }


_EVALUATORS = {
    # System-level evaluators
    "research_and_generation": _eval_case_01_research_and_generation,
    "pdf_upload_and_revision": _eval_case_02_pdf_upload_and_revision,
    "security_latex_injection": _eval_case_03_latex_injection_block,
    "pii_redaction": _eval_case_04_pii_redaction,
    "context_compaction": _eval_case_05_context_compaction,
    "hitl_confirmation_gate": _eval_case_06_hitl_confirmation_gate,
    # Subagent-level evaluators
    "subagent_job_description": _eval_subagent_job_description,
    "subagent_pdf_parser": _eval_subagent_pdf_parser,
    "subagent_candidate_research": _eval_subagent_candidate_research,
    "subagent_latex_pipeline": _eval_subagent_latex_pipeline,
    "subagent_context_summary": _eval_subagent_context_summary,
}


def _summarize_scope(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes total, passed, and pass_rate for a subset of evaluation results."""
    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    rate = round(passed / total, 4) if total > 0 else 0.0
    return {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": rate,
        "results": records,
    }


def run_evaluation_suite(dataset_path: Path = GOLDEN_DATASET_PATH) -> dict[str, Any]:
    """Executes all system and subagent golden evaluation cases.

    Args:
        dataset_path: Path to the JSON golden dataset file.

    Returns:
        Summary dictionary broken down by `system_evals` and `subagent_evals`,
        plus overall `pass_rate` and `category_scores`.
    """
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset.get("cases", [])

    results: list[dict[str, Any]] = []
    category_totals: dict[str, list[bool]] = {}

    for case in cases:
        case_id = case["id"]
        category = case["category"]
        scope = case.get("eval_scope") or (
            "subagent" if category.startswith("subagent_") else "system"
        )
        evaluator = _EVALUATORS.get(category)
        passed = False
        details: dict[str, Any] = {}
        error_msg = ""

        if evaluator is None:
            error_msg = f"No evaluator registered for category '{category}'"
        else:
            try:
                passed, details = evaluator(case)
            except (AssertionError, ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                passed = False
                error_msg = f"{type(exc).__name__}: {exc}"

        category_totals.setdefault(category, []).append(passed)
        results.append(
            {
                "id": case_id,
                "eval_scope": scope,
                "category": category,
                "passed": passed,
                "details": details,
                "error": error_msg or None,
            }
        )

    system_records = [r for r in results if r["eval_scope"] == "system"]
    subagent_records = [r for r in results if r["eval_scope"] == "subagent"]

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r["passed"])
    pass_rate = round(passed_cases / total_cases, 4) if total_cases > 0 else 0.0
    category_scores = {
        cat: round(sum(1 for ok in outcomes if ok) / len(outcomes), 4)
        for cat, outcomes in category_totals.items()
    }

    return {
        "suite_name": dataset.get("suite_name", "golden-evals"),
        "version": dataset.get("version", "2.0.0"),
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "pass_rate": pass_rate,
        "system_evals": _summarize_scope(system_records),
        "subagent_evals": _summarize_scope(subagent_records),
        "category_scores": category_scores,
    }


def main() -> int:
    """CLI entrypoint running the evaluation suite and enforcing a 100% pass gate."""
    summary = run_evaluation_suite()
    print(json.dumps(summary, indent=2))
    return 0 if summary["pass_rate"] >= 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
