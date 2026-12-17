"""Tools for researching a candidate's public web and LinkedIn background."""

from __future__ import annotations

import json
import re
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from resume_agent.config.settings import get_settings
from resume_agent.observability.logging import get_logger
from resume_agent.schemas.models import (
    CandidateProfileOutput,
    CandidateResearchInput,
    EducationEntry,
    ExperienceEntry,
    ProjectEntry,
    ResumeProfile,
    TechnicalSkills,
    ToolResponse,
)

logger = get_logger("tools.profile_search_tools")


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extracts a JSON object from model output, stripping markdown code fences."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _extract_grounding_urls(response: Any) -> list[str]:
    """Extracts unique public web URLs from Gemini grounding metadata."""
    urls: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        metadata = getattr(candidate, "grounding_metadata", None)
        if not metadata:
            continue
        chunks = getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None) if web else None
            if uri and uri not in urls:
                urls.append(uri)
    return urls[:8]


def _slugify_handle(name: str) -> str:
    """Builds a clean URL-safe handle slug from a person's name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "candidate"


def _build_demo_candidate_profile(payload: CandidateResearchInput) -> CandidateProfileOutput:
    """Returns a clearly-marked synthetic/demo CandidateProfileOutput requiring human verification."""
    name = payload.person_name.strip()
    hint = (payload.context_hint or "Software Engineering").strip()
    slug = _slugify_handle(name)
    linkedin = (
        payload.linkedin_url.strip()
        if payload.linkedin_url and payload.linkedin_url.strip()
        else f"https://linkedin.com/in/{slug}"
    )
    github = f"https://github.com/{slug.replace('-', '')}"

    inferred = ResumeProfile(
        full_name=name,
        phone="",
        email="",
        linkedin=linkedin,
        github=github,
        education=[
            EducationEntry(
                institution="State University (Demo Synthetic Placeholder)",
                location="United States",
                degree="B.S. in Computer Science",
                dates="Aug. 2018 -- May 2022",
            )
        ],
        experience=[
            ExperienceEntry(
                role="Software Engineer (Demo Synthetic Draft)",
                dates="June 2022 -- Present",
                organization=hint if len(hint) <= 40 else "Tech Organization",
                location="Remote",
                bullets=[
                    f"[DEMO PLACEHOLDER — VERIFY] Built backend services and APIs aligned with {hint}.",
                    "[DEMO PLACEHOLDER — VERIFY] Improved service reliability, automated test coverage, and observability.",
                ],
            )
        ],
        projects=[
            ProjectEntry(
                name="Open-Source Workflow Tooling (Demo Placeholder)",
                technologies="Python, FastAPI, Docker, PostgreSQL",
                dates="2023 -- Present",
                bullets=[
                    "[DEMO PLACEHOLDER — VERIFY] Designed modular CLI and web automation workflows with structured schemas."
                ],
            )
        ],
        skills=TechnicalSkills(
            languages=["Python", "TypeScript", "SQL"],
            frameworks=["FastAPI", "React", "Flask"],
            developer_tools=["Git", "Docker", "Kubernetes", "GCP"],
            libraries=["Pydantic", "pandas", "OpenTelemetry"],
        ),
    )

    return CandidateProfileOutput(
        person_name=name,
        headline=f"{hint} | Software & AI Systems (Demo Synthetic Profile)",
        gemini_summary=(
            f"[DEMO MODE SYNTHETIC SUMMARY] Generated a draft public-profile scaffold for {name} "
            f"(context hint: '{hint}'). Because live Google Search grounding is inactive in demo mode, "
            "all inferred roles, education, dates, and URLs are placeholders that MUST be confirmed or "
            "edited by the candidate before final LaTeX compilation."
        ),
        linkedin_url=linkedin,
        github_url=github,
        inferred_profile=inferred,
        confidence_notes=[
            "DEMO MODE: No live web or LinkedIn lookup was performed; treat all inferred entries as synthetic placeholders.",
            "HUMAN VERIFICATION REQUIRED: Confirm exact employer names, dates, degree title, and metric numbers with the user.",
            "Contact email and phone number were intentionally left blank pending user confirmation.",
        ],
        sources=[
            f"https://www.google.com/search?q=site:linkedin.com/in+{name.replace(' ', '+')}",
            "Demo Mode Synthetic Profile (set GOOGLE_API_KEY for live Gemini Google Search grounding)",
        ],
    )


def _research_candidate_live(payload: CandidateResearchInput) -> CandidateProfileOutput:
    """Queries Gemini with Google Search grounding across public web and LinkedIn."""
    settings = get_settings()
    if settings.google_genai_use_vertexai:
        client = genai.Client(
            vertexai=True,
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )
    else:
        client = genai.Client(api_key=settings.google_api_key)

    search_hint = payload.context_hint or "No extra context hint provided"
    linkedin_hint = payload.linkedin_url or f'Search query: site:linkedin.com/in "{payload.person_name}"'

    prompt = f"""Research the public professional background of this candidate using Google Search (including `site:linkedin.com/in`, GitHub, personal websites, or public talks/publications).
Do NOT fabricate employers, degrees, or metrics if you cannot verify them; note uncertainties in `confidence_notes`.

Return ONLY a valid JSON object matching this exact schema:
{{
  "person_name": "string",
  "headline": "string",
  "gemini_summary": "string",
  "linkedin_url": "string",
  "github_url": "string",
  "inferred_profile": {{
    "full_name": "string",
    "phone": "",
    "email": "",
    "linkedin": "string",
    "github": "string",
    "education": [
      {{"institution": "string", "location": "string", "degree": "string", "dates": "string"}}
    ],
    "experience": [
      {{"role": "string", "dates": "string", "organization": "string", "location": "string", "bullets": ["string"]}}
    ],
    "projects": [
      {{"name": "string", "technologies": "string", "dates": "string", "bullets": ["string"]}}
    ],
    "skills": {{
      "languages": ["string"],
      "frameworks": ["string"],
      "developer_tools": ["string"],
      "libraries": ["string"]
    }}
  }},
  "confidence_notes": ["string"],
  "sources": ["string"]
}}

Candidate Name: {payload.person_name}
Disambiguation Hint: {search_hint}
LinkedIn Reference: {linkedin_hint}
"""
    response = client.models.generate_content(
        model=settings.research_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.2,
        ),
    )
    raw_text = response.text or ""
    parsed_dict = _extract_json_block(raw_text)
    grounding_urls = _extract_grounding_urls(response)
    if grounding_urls:
        existing_sources = parsed_dict.get("sources") or []
        parsed_dict["sources"] = list(dict.fromkeys([*existing_sources, *grounding_urls]))[:10]
    notes = parsed_dict.get("confidence_notes") or []
    if not any("verify" in n.lower() or "confirm" in n.lower() for n in notes):
        notes.append("Please verify all publicly discovered dates, titles, and achievements before compiling.")
    parsed_dict["confidence_notes"] = notes
    return CandidateProfileOutput.model_validate(parsed_dict)


def research_candidate_public_profile(
    person_name: str,
    context_hint: str = "",
    linkedin_url: str = "",
) -> dict[str, Any]:
    """Researches a candidate's public web and LinkedIn background for resume drafting.

    Validates input via `CandidateResearchInput`. In live mode, uses Gemini with
    Google Search grounding (targeting public web + `site:linkedin.com/in`) to
    synthesize a `CandidateProfileOutput` with a `gemini_summary`, draft
    `inferred_profile`, and `confidence_notes` flagging items needing human
    confirmation. In demo mode, returns a clearly-marked synthetic draft.

    Args:
        person_name: Candidate's full name (2-120 characters).
        context_hint: Optional disambiguation hint (company, university, city, GitHub handle).
        linkedin_url: Optional public LinkedIn profile URL.

    Returns:
        Serialized `ToolResponse` dictionary containing `CandidateProfileOutput`
        in `data` on success, or guided `recovery_instructions` on error.
    """
    try:
        payload = CandidateResearchInput(
            person_name=person_name,
            context_hint=context_hint or None,
            linkedin_url=linkedin_url or None,
        )
    except ValidationError as exc:
        return ToolResponse(
            status="error",
            error_code="INVALID_CANDIDATE_RESEARCH_INPUT",
            error_message=f"Invalid candidate research input: {exc}",
            recovery_instructions=(
                "Provide a valid `person_name` (2-120 chars), optional `context_hint` (<= 200 chars), "
                "and optional `linkedin_url` (<= 250 chars), then retry."
            ),
        ).model_dump()

    settings = get_settings()
    if settings.is_live_mode:
        try:
            output = _research_candidate_live(payload)
            return ToolResponse(status="success", data=output.model_dump()).model_dump()
        except Exception as exc:
            logger.warning(
                "live_candidate_research_failed_fallback",
                error=str(exc),
            )
            if settings.agent_execution_mode == "live":
                return ToolResponse(
                    status="error",
                    error_code="CANDIDATE_RESEARCH_API_ERROR",
                    error_message=f"Live candidate profile search failed: {exc}",
                    recovery_instructions=(
                        "Check GOOGLE_API_KEY / Vertex AI configuration, or ask the user to provide "
                        "their background details or upload an existing PDF resume."
                    ),
                ).model_dump()

    output = _build_demo_candidate_profile(payload)
    return ToolResponse(status="success", data=output.model_dump()).model_dump()
