"""Tools for researching target job roles, ATS keywords, and company expectations."""

from __future__ import annotations

import json
import re
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from resume_agent.config.settings import get_settings
from resume_agent.observability.logging import get_logger
from resume_agent.schemas.models import JobResearchInput, JobResearchOutput, ToolResponse

logger = get_logger("tools.job_search_tools")


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extracts a JSON object from raw model output, stripping markdown fences."""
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
    """Extracts web source URLs from Gemini grounding metadata if present."""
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


def _extract_jd_keywords(job_description_text: str) -> list[str]:
    """Extracts high-signal technical keywords from a pasted job description."""
    if not job_description_text:
        return []
    known_terms = [
        "Python", "Go", "Java", "TypeScript", "JavaScript", "C++", "Rust", "SQL",
        "Kubernetes", "Docker", "Terraform", "GCP", "AWS", "Azure", "FastAPI",
        "Flask", "React", "Next.js", "PostgreSQL", "Redis", "Kafka", "Spark",
        "PyTorch", "TensorFlow", "LLM", "RAG", "ADK", "A2A", "OpenTelemetry",
        "CI/CD", "Microservices", "REST", "gRPC", "GraphQL", "Distributed Systems",
        "System Design", "Unit Testing", "Observability", "Prometheus", "Grafana",
    ]
    lowered = job_description_text.lower()
    matched = [term for term in known_terms if term.lower() in lowered]
    return matched[:15]


def _build_demo_job_research(payload: JobResearchInput) -> JobResearchOutput:
    """Generates rich, realistic job research tailored to role, company, and optional JD."""
    title = payload.job_title.strip()
    company = (payload.company or "General Tech Industry").strip()
    seniority = (payload.seniority or "").strip()
    normalized_title = f"{seniority} {title}".strip() if seniority and seniority.lower() not in title.lower() else title
    lower_title = normalized_title.lower()

    jd_terms = _extract_jd_keywords(payload.job_description_text or "")

    if any(k in lower_title for k in ("ml", "machine learning", "ai", "agent", "llm")):
        base_skills = [
            "Python", "PyTorch", "LLM Orchestration", "RAG Pipelines",
            "Vertex AI / Gemini API", "Docker", "Kubernetes", "SQL", "FastAPI",
        ]
        responsibilities = [
            f"Design, evaluate, and productionize AI/ML and multi-agent workflows for {company}.",
            "Build reliable evaluation harnesses, latency/cost guardrails, and observability pipelines.",
            "Collaborate with product and platform teams to ship low-latency inference services.",
            "Optimize model routing, prompt/context management, and retrieval quality at scale.",
        ]
        ats_keywords = [
            "Large Language Models", "Agentic Workflows", "Prompt Engineering",
            "Evaluation Harness", "Vector Search", "Distributed Inference",
            "Observability", "OpenTelemetry", "CI/CD",
        ]
    elif any(k in lower_title for k in ("frontend", "ui", "full stack", "fullstack", "web")):
        base_skills = [
            "TypeScript", "React", "Next.js", "HTML5/CSS3", "Node.js",
            "Python", "REST / GraphQL", "PostgreSQL", "Playwright",
        ]
        responsibilities = [
            f"Architect accessible, responsive web applications and design systems at {company}.",
            "Optimize Core Web Vitals, client-side state, and streaming API integrations.",
            "Partner with backend engineers and designers on end-to-end product delivery.",
            "Maintain automated browser E2E and unit test coverage across critical flows.",
        ]
        ats_keywords = [
            "TypeScript", "React", "Accessibility (WCAG)", "State Management",
            "Core Web Vitals", "REST APIs", "E2E Testing", "Design Systems",
        ]
    elif any(k in lower_title for k in ("data", "analytics", "pipeline")):
        base_skills = [
            "Python", "SQL", "Apache Spark", "BigQuery / Snowflake", "dbt",
            "Airflow", "Terraform", "Docker", "Data Modeling",
        ]
        responsibilities = [
            f"Build fault-tolerant batch and streaming data pipelines supporting analytics at {company}.",
            "Enforce data quality contracts, lineage tracking, and SLA observability.",
            "Optimize warehouse query performance and storage partitioning for cost efficiency.",
            "Partner with ML and product stakeholders to deliver curated feature tables.",
        ]
        ats_keywords = [
            "ETL / ELT", "Data Warehousing", "Distributed Processing", "SQL Optimization",
            "Data Governance", "Streaming Pipelines", "CI/CD", "Observability",
        ]
    else:
        base_skills = [
            "Python", "Go", "TypeScript", "PostgreSQL", "Redis",
            "Docker", "Kubernetes", "Terraform", "REST / gRPC",
        ]
        responsibilities = [
            f"Design, build, and operate scalable backend services and APIs at {company}.",
            "Drive reliability, automated testing, and OpenTelemetry-based observability.",
            "Conduct architecture design reviews and mentor engineers across teams.",
            "Reduce latency, improve throughput, and automate cloud infrastructure via IaC.",
        ]
        ats_keywords = [
            "Distributed Systems", "Microservices", "System Design", "High Availability",
            "Automated Testing", "Observability", "Latency Optimization", "CI/CD",
        ]

    merged_skills = list(dict.fromkeys(jd_terms + base_skills))[:12]
    merged_ats = list(dict.fromkeys(jd_terms + ats_keywords))[:14]

    tailoring_advice = [
        f"Mirror exact terminology from {company}'s target role ({normalized_title}) in bullet action verbs and skills.",
        "Quantify every Experience bullet with concrete metrics (latency ms, % improvement, QPS, or cost savings).",
        "Place the most role-relevant technical projects and work experience within the top half of page 1.",
        "Keep Technical Skills grouped cleanly (Languages, Frameworks, Developer Tools, Libraries) for ATS parsers.",
    ]
    if payload.job_description_text:
        tailoring_advice.insert(
            0,
            "Incorporate extracted job description keywords naturally inside quantified STAR impact bullets.",
        )

    return JobResearchOutput(
        job_title=normalized_title,
        company=company,
        core_responsibilities=responsibilities,
        required_skills=merged_skills,
        ats_keywords=merged_ats,
        tailoring_advice=tailoring_advice,
        sources=[
            f"https://www.google.com/search?q={title.replace(' ', '+')}+{company.replace(' ', '+')}+job+requirements",
            "Demo Mode Synthesis (set GOOGLE_API_KEY for live Gemini Google Search grounding)",
        ],
    )


def _research_live_with_gemini(payload: JobResearchInput) -> JobResearchOutput:
    """Queries Gemini with Google Search grounding to research a target job role."""
    settings = get_settings()
    if settings.google_genai_use_vertexai:
        client = genai.Client(
            vertexai=True,
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )
    else:
        client = genai.Client(api_key=settings.google_api_key)

    jd_section = (
        f"\nProvided Job Description Text:\n{payload.job_description_text}\n"
        if payload.job_description_text
        else ""
    )
    prompt = f"""Research the following target job role using Google Search and analyze any provided job description.
Return ONLY a valid JSON object matching this exact schema:
{{
  "job_title": "string",
  "company": "string",
  "core_responsibilities": ["string", ...],
  "required_skills": ["string", ...],
  "ats_keywords": ["string", ...],
  "tailoring_advice": ["string", ...],
  "sources": ["string", ...]
}}

Target Role: {payload.job_title}
Target Company: {payload.company or "General Industry"}
Seniority: {payload.seniority or "Not specified"}
{jd_section}
Focus on real-world expectations, concrete technical stack keywords, ATS phrases, and actionable resume tailoring guidance.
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
    return JobResearchOutput.model_validate(parsed_dict)


def research_target_job_role(
    job_title: str,
    company: str = "",
    seniority: str = "",
    job_description_text: str = "",
) -> dict[str, Any]:
    """Researches a target job role, required skills, and ATS keywords.

    Validates input parameters via `JobResearchInput`. In live mode, invokes
    Gemini with Google Search grounding to gather real-time role expectations
    and ATS terminology. In demo mode (or when no valid API key is present),
    produces a deterministic, role-tailored `JobResearchOutput`.

    Args:
        job_title: Target job title (e.g., "Senior Backend Engineer").
        company: Optional target company name (e.g., "Stripe").
        seniority: Optional seniority level (e.g., "Senior", "Staff", "New Grad").
        job_description_text: Optional pasted job description text for keyword extraction.

    Returns:
        Serialized `ToolResponse` dictionary containing `JobResearchOutput` in
        `data` on success, or guided `recovery_instructions` on validation or
        research error.
    """
    try:
        payload = JobResearchInput(
            job_title=job_title,
            company=company or None,
            seniority=seniority or None,
            job_description_text=job_description_text or None,
        )
    except ValidationError as exc:
        return ToolResponse(
            status="error",
            error_code="INVALID_JOB_RESEARCH_INPUT",
            error_message=f"Invalid job research arguments: {exc}",
            recovery_instructions=(
                "Provide a non-empty `job_title` between 2 and 120 characters, "
                "optional `company` <= 120 chars, optional `seniority` <= 60 chars, "
                "and optional `job_description_text` <= 12000 chars, then retry."
            ),
        ).model_dump()

    settings = get_settings()
    if settings.is_live_mode:
        try:
            output = _research_live_with_gemini(payload)
            return ToolResponse(status="success", data=output.model_dump()).model_dump()
        except Exception as exc:
            logger.warning(
                "live_job_research_failed_fallback",
                error=str(exc),
            )
            if settings.agent_execution_mode == "live":
                return ToolResponse(
                    status="error",
                    error_code="JOB_RESEARCH_API_ERROR",
                    error_message=f"Live job research failed: {exc}",
                    recovery_instructions=(
                        "Verify GOOGLE_API_KEY / Vertex AI credentials and retry, or pass "
                        "the full job description text in `job_description_text`."
                    ),
                ).model_dump()

    output = _build_demo_job_research(payload)
    return ToolResponse(status="success", data=output.model_dump()).model_dump()
