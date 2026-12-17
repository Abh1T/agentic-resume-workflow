"""A2UI v0.9 declarative UI surface builders for the ResumeCraft AI web client."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from resume_agent.schemas.models import A2UISurface


def _new_surface_id(prefix: str) -> str:
    """Generates a unique surface identifier for an A2UI card."""
    return f"{prefix}-{uuid4().hex[:8]}"


def build_job_research_surface(job_data: dict[str, Any]) -> A2UISurface:
    """Builds an A2UI card summarizing target job research and ATS keywords.

    Args:
        job_data: Dictionary matching ``JobResearchOutput`` fields.

    Returns:
        An ``A2UISurface`` with ``component_type="job_research_card"``.
    """
    job_title = str(job_data.get("job_title", "Target Role"))
    company = str(job_data.get("company", "General Industry"))

    return A2UISurface(
        surface_id=_new_surface_id("job-research"),
        component_type="job_research_card",
        title=f"Target Role Insights: {job_title} @ {company}",
        data={
            "job_title": job_title,
            "company": company,
            "core_responsibilities": list(job_data.get("core_responsibilities", [])),
            "required_skills": list(job_data.get("required_skills", [])),
            "ats_keywords": list(job_data.get("ats_keywords", [])),
            "tailoring_advice": list(job_data.get("tailoring_advice", [])),
            "sources": list(job_data.get("sources", [])),
        },
        actions=[],
    )


def build_candidate_verification_surface(
    candidate_data: dict[str, Any],
    gate_id: str,
) -> A2UISurface:
    """Builds an A2UI card for confirming synthesized candidate public profile data.

    Args:
        candidate_data: Dictionary matching ``CandidateProfileOutput`` fields.
        gate_id: Unique HITL confirmation gate identifier.

    Returns:
        An ``A2UISurface`` with ``component_type="candidate_verification_card"``.
    """
    person_name = str(candidate_data.get("person_name", "Candidate"))

    return A2UISurface(
        surface_id=_new_surface_id("candidate-verify"),
        component_type="candidate_verification_card",
        title=f"Verify Candidate Profile: {person_name}",
        data={
            "gate_id": gate_id,
            "person_name": person_name,
            "headline": str(candidate_data.get("headline", "")),
            "gemini_summary": str(candidate_data.get("gemini_summary", "")),
            "linkedin_url": str(candidate_data.get("linkedin_url", "")),
            "github_url": str(candidate_data.get("github_url", "")),
            "inferred_profile": dict(candidate_data.get("inferred_profile", {})),
            "confidence_notes": list(candidate_data.get("confidence_notes", [])),
            "sources": list(candidate_data.get("sources", [])),
        },
        actions=[
            {
                "action": "confirm_profile",
                "label": "Confirm Profile",
                "gate_id": gate_id,
                "style": "primary",
                "testid": "confirm-profile-btn",
            },
            {
                "action": "request_revision",
                "label": "Request Revisions",
                "gate_id": gate_id,
                "style": "secondary",
                "testid": "request-revision-btn",
            },
        ],
    )


def build_pdf_revision_surface(parsed_data: dict[str, Any]) -> A2UISurface:
    """Builds an A2UI card displaying parsed PDF resume content and identified gaps.

    Args:
        parsed_data: Dictionary matching ``ParsedResumeOutput`` fields.

    Returns:
        An ``A2UISurface`` with ``component_type="pdf_revision_card"``.
    """
    source_filename = str(parsed_data.get("source_filename", "resume.pdf"))

    return A2UISurface(
        surface_id=_new_surface_id("pdf-revision"),
        component_type="pdf_revision_card",
        title=f"Parsed PDF Resume: {source_filename}",
        data={
            "source_filename": source_filename,
            "page_count": int(parsed_data.get("page_count", 0)),
            "raw_text_preview": str(parsed_data.get("raw_text_preview", "")),
            "extracted_profile": dict(parsed_data.get("extracted_profile", {})),
            "identified_gaps": list(parsed_data.get("identified_gaps", [])),
        },
        actions=[
            {
                "action": "request_revision",
                "label": "Customize Revision Goals",
                "style": "secondary",
                "testid": "request-revision-btn",
            },
        ],
    )


def build_hitl_approval_surface(
    profile_data: dict[str, Any],
    self_eval: dict[str, Any],
    gate_id: str,
) -> A2UISurface:
    """Builds a Human-in-the-Loop approval gate card prior to PDF compilation.

    Args:
        profile_data: Structured ``ResumeProfile`` dictionary ready for compilation.
        self_eval: ``ResumeSelfEvalResult`` dictionary with ATS and safety checks.
        gate_id: Unique HITL confirmation gate identifier.

    Returns:
        An ``A2UISurface`` with ``component_type="hitl_approval_card"``.
    """
    full_name = str(profile_data.get("full_name", "Candidate"))

    return A2UISurface(
        surface_id=_new_surface_id("hitl-approval"),
        component_type="hitl_approval_card",
        title=f"Confirm Resume Before PDF Compilation: {full_name}",
        data={
            "gate_id": gate_id,
            "profile": dict(profile_data),
            "self_eval": {
                "passed": bool(self_eval.get("passed", False)),
                "ats_score": int(self_eval.get("ats_score", 0)),
                "template_compliant": bool(self_eval.get("template_compliant", False)),
                "security_clean": bool(self_eval.get("security_clean", False)),
                "feedback": list(self_eval.get("feedback", [])),
            },
        },
        actions=[
            {
                "action": "approve_compile",
                "label": "Approve & Compile PDF",
                "gate_id": gate_id,
                "style": "primary",
                "testid": "approve-compile-btn",
            },
            {
                "action": "request_revision",
                "label": "Request Revisions",
                "gate_id": gate_id,
                "style": "secondary",
                "testid": "request-revision-btn",
            },
        ],
    )


def build_compiled_resume_surface(
    compile_data: dict[str, Any],
    self_eval: dict[str, Any],
) -> A2UISurface:
    """Builds an A2UI card with inline PDF preview, LaTeX source, and download links.

    Args:
        compile_data: Dictionary matching ``LatexCompilationResult`` fields.
        self_eval: Dictionary matching ``ResumeSelfEvalResult`` fields.

    Returns:
        An ``A2UISurface`` with ``component_type="compiled_resume_card"``.
    """
    artifact_id = str(compile_data.get("artifact_id", ""))
    pdf_url = f"/api/artifacts/{artifact_id}.pdf" if artifact_id else ""
    tex_url = f"/api/artifacts/{artifact_id}.tex" if artifact_id else ""

    return A2UISurface(
        surface_id=_new_surface_id("compiled-resume"),
        component_type="compiled_resume_card",
        title="Compiled LaTeX Resume Ready",
        data={
            "success": bool(compile_data.get("success", False)),
            "artifact_id": artifact_id,
            "pdf_url": pdf_url,
            "tex_url": tex_url,
            "page_count": int(compile_data.get("page_count", 1)),
            "latex_source": str(compile_data.get("latex_source", "")),
            "self_eval": {
                "passed": bool(self_eval.get("passed", False)),
                "ats_score": int(self_eval.get("ats_score", 0)),
                "template_compliant": bool(self_eval.get("template_compliant", False)),
                "security_clean": bool(self_eval.get("security_clean", False)),
                "feedback": list(self_eval.get("feedback", [])),
            },
        },
        actions=[
            {
                "action": "download_pdf",
                "label": "Download PDF",
                "url": pdf_url,
                "style": "primary",
                "testid": "pdf-download-link",
            },
            {
                "action": "download_tex",
                "label": "Download .tex",
                "url": tex_url,
                "style": "secondary",
                "testid": "tex-download-link",
            },
        ],
    )


def build_compaction_banner(metrics: dict[str, Any]) -> A2UISurface:
    """Builds an A2UI notification banner when context compaction is triggered.

    Args:
        metrics: Context window utilization and compaction statistics.

    Returns:
        An ``A2UISurface`` with ``component_type="context_compaction_banner"``.
    """
    utilization_pct = round(float(metrics.get("utilization_ratio", 0.0)) * 100, 1)

    return A2UISurface(
        surface_id=_new_surface_id("compaction-banner"),
        component_type="context_compaction_banner",
        title=f"Context Window Compacted ({utilization_pct}% threshold reached)",
        data={
            "tokens_before": int(metrics.get("tokens_before", 0)),
            "tokens_after": int(metrics.get("tokens_after", 0)),
            "max_tokens": int(metrics.get("max_tokens", 128_000)),
            "utilization_ratio": float(metrics.get("utilization_ratio", 0.0)),
            "turns_summarized": int(metrics.get("turns_summarized", 0)),
            "sliding_window_kept": int(metrics.get("sliding_window_kept", 6)),
            "summary_preview": str(
                metrics.get(
                    "summary_preview",
                    "Older conversation turns were summarized via Gemini Flash to preserve context budget.",
                )
            ),
        },
        actions=[],
    )


def build_error_recovery_surface(
    error_code: str,
    message: str,
    recovery: str,
) -> A2UISurface:
    """Builds an A2UI error recovery card explaining why an action failed and how to fix it.

    Args:
        error_code: Machine-readable error code (e.g., ``LATEX_SECURITY_VIOLATION``).
        message: Human-readable explanation of the failure.
        recovery: Actionable recovery guidance for the user or agent.

    Returns:
        An ``A2UISurface`` with ``component_type="error_recovery_card"``.
    """
    return A2UISurface(
        surface_id=_new_surface_id("error-recovery"),
        component_type="error_recovery_card",
        title=f"Action Blocked ({error_code})",
        data={
            "error_code": error_code,
            "message": message,
            "recovery_instructions": recovery,
        },
        actions=[
            {
                "action": "request_revision",
                "label": "Revise & Retry",
                "style": "secondary",
                "testid": "request-revision-btn",
            },
        ],
    )
