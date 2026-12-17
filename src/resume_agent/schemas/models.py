"""Explicit Pydantic v2 JSON schemas for all tools, agents, and A2UI payloads."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolResponse(BaseModel):
    """Standardized tool response envelope with guided error recovery for LLMs."""

    status: Literal["success", "error", "pending_confirmation"] = Field(
        description="Outcome status of the tool invocation."
    )
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured payload returned on success.",
    )
    error_code: str | None = Field(
        default=None,
        description="Machine-readable error code when status is 'error'.",
    )
    error_message: str | None = Field(
        default=None,
        description="Human-readable summary of what failed.",
    )
    recovery_instructions: str | None = Field(
        default=None,
        description="Actionable recovery guidance telling the LLM how to fix and retry.",
    )


class JobResearchInput(BaseModel):
    """Input schema for researching a target job role."""

    job_title: str = Field(min_length=2, max_length=120, description="Target job title.")
    company: str | None = Field(
        default=None,
        max_length=120,
        description="Optional target company name.",
    )
    seniority: str | None = Field(
        default=None,
        max_length=60,
        description="Optional seniority level (e.g., Junior, Senior, Staff).",
    )
    job_description_text: str | None = Field(
        default=None,
        max_length=12000,
        description="Optional pasted job description text to analyze alongside web search.",
    )


class JobResearchOutput(BaseModel):
    """Structured findings about a target job role and ATS optimization criteria."""

    job_title: str = Field(description="Normalized target job title.")
    company: str = Field(default="General Industry", description="Target company or industry.")
    core_responsibilities: list[str] = Field(
        default_factory=list,
        description="Primary responsibilities expected in this role.",
    )
    required_skills: list[str] = Field(
        default_factory=list,
        description="Hard technical skills and frameworks required.",
    )
    ats_keywords: list[str] = Field(
        default_factory=list,
        description="High-signal ATS keywords to naturally incorporate.",
    )
    tailoring_advice: list[str] = Field(
        default_factory=list,
        description="Concrete resume tailoring recommendations.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Public web sources consulted.",
    )


class EducationEntry(BaseModel):
    """A single education entry matching Jake's LaTeX resume template."""

    institution: str = Field(description="University or college name.")
    location: str = Field(default="", description="City, State or Country.")
    degree: str = Field(description="Degree title and major/minor.")
    dates: str = Field(description="Attendance dates (e.g., Aug. 2018 -- May 2022).")


class ExperienceEntry(BaseModel):
    """A single work experience entry matching Jake's LaTeX resume template."""

    role: str = Field(description="Job title.")
    dates: str = Field(description="Employment period (e.g., June 2022 -- Present).")
    organization: str = Field(description="Employer or organization name.")
    location: str = Field(default="", description="City, State or Remote.")
    bullets: list[str] = Field(
        default_factory=list,
        description="Quantified impact bullets (STAR format).",
    )


class ProjectEntry(BaseModel):
    """A single project entry matching Jake's LaTeX resume template."""

    name: str = Field(description="Project name.")
    technologies: str = Field(description="Comma-separated tech stack.")
    dates: str = Field(default="", description="Project timeframe.")
    bullets: list[str] = Field(
        default_factory=list,
        description="Concise technical achievement bullets.",
    )


class TechnicalSkills(BaseModel):
    """Categorized technical skills section."""

    languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    developer_tools: list[str] = Field(default_factory=list)
    libraries: list[str] = Field(default_factory=list)


class ResumeProfile(BaseModel):
    """Complete structured resume content used to populate the LaTeX template."""

    full_name: str = Field(description="Candidate full name.")
    phone: str = Field(default="", description="Phone number.")
    email: str = Field(default="", description="Email address.")
    linkedin: str = Field(default="", description="LinkedIn profile URL or handle.")
    github: str = Field(default="", description="GitHub profile URL or handle.")
    education: list[EducationEntry] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    skills: TechnicalSkills = Field(default_factory=TechnicalSkills)


class ParsedResumeOutput(BaseModel):
    """Structured output returned by the PDF Resume Parser agent."""

    source_filename: str = Field(description="Uploaded PDF filename.")
    page_count: int = Field(ge=0, description="Number of pages in the PDF.")
    raw_text_preview: str = Field(description="Truncated preview of extracted text.")
    extracted_profile: ResumeProfile = Field(description="Structured resume sections.")
    identified_gaps: list[str] = Field(
        default_factory=list,
        description="Detected resume improvement opportunities.",
    )


class CandidateResearchInput(BaseModel):
    """Input schema for researching a candidate's public web and LinkedIn background."""

    person_name: str = Field(min_length=2, max_length=120, description="Candidate full name.")
    context_hint: str | None = Field(
        default=None,
        max_length=200,
        description="Optional disambiguation hint (e.g., company, university, city, GitHub).",
    )
    linkedin_url: str | None = Field(
        default=None,
        max_length=250,
        description="Optional public LinkedIn profile URL.",
    )


class CandidateProfileOutput(BaseModel):
    """Gemini-synthesized summary of a candidate's public background."""

    person_name: str = Field(description="Candidate full name.")
    headline: str = Field(description="Professional headline.")
    gemini_summary: str = Field(description="Concise synthesized narrative of background.")
    linkedin_url: str = Field(default="", description="Discovered or provided LinkedIn URL.")
    github_url: str = Field(default="", description="Discovered public GitHub URL.")
    inferred_profile: ResumeProfile = Field(
        description="Structured draft resume profile inferred from public sources."
    )
    confidence_notes: list[str] = Field(
        default_factory=list,
        description="Disambiguation or verification notes requiring human confirmation.",
    )
    sources: list[str] = Field(default_factory=list, description="Public sources cited.")


class LatexCompilationResult(BaseModel):
    """Result of compiling generated LaTeX into a PDF."""

    success: bool = Field(description="Whether pdflatex exited cleanly and produced a PDF.")
    artifact_id: str = Field(default="", description="Generated artifact identifier.")
    pdf_path: str = Field(default="", description="Path to compiled PDF artifact.")
    tex_path: str = Field(default="", description="Path to generated .tex source.")
    page_count: int = Field(default=0, description="Compiled PDF page count.")
    latex_source: str = Field(default="", description="Validated LaTeX source code.")
    compiler_errors: list[str] = Field(
        default_factory=list,
        description="Extracted LaTeX errors if compilation failed.",
    )
    recovery_instructions: str | None = Field(
        default=None,
        description="Actionable fix instructions for the LLM when compilation fails.",
    )


class ResumeSelfEvalResult(BaseModel):
    """Automated self-evaluation guardrail output before final delivery."""

    passed: bool = Field(description="Whether the resume passes quality and safety gates.")
    ats_score: int = Field(ge=0, le=100, description="Estimated ATS alignment score (0-100).")
    template_compliant: bool = Field(description="Matches Jake Gutierrez LaTeX template structure.")
    security_clean: bool = Field(description="No unsafe LaTeX macros or prompt injections.")
    feedback: list[str] = Field(default_factory=list, description="Actionable critique points.")


class A2UISurface(BaseModel):
    """A2UI v0.9 declarative surface payload rendered by the web client."""

    surface_id: str = Field(description="Unique ID for this UI surface.")
    component_type: Literal[
        "job_research_card",
        "candidate_verification_card",
        "pdf_revision_card",
        "hitl_approval_card",
        "compiled_resume_card",
        "context_compaction_banner",
        "error_recovery_card",
    ] = Field(description="Registered A2UI component type.")
    title: str = Field(description="Display title of the card.")
    data: dict[str, Any] = Field(default_factory=dict, description="Component properties.")
    actions: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Interactive user actions (e.g., approve, revise, confirm_profile).",
    )
