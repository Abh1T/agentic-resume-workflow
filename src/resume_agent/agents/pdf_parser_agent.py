"""PDF Resume Parser Specialist ADK agent and A2A AgentCard."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent

from resume_agent.config.settings import ModelRouter, get_settings
from resume_agent.tools.pdf_parser_tools import extract_resume_pdf_content

AGENT_SLUG = "pdf_parser"
AGENT_NAME = "pdf_resume_parser_agent"

_INSTRUCTION = """You are the PDF Resume Parser & Gap Diagnostic Specialist Agent.

CONSTITUTION & OPERATING RULES:
1. Your mission is to accurately extract text and structured sections from an
   existing PDF resume and diagnose ATS, formatting, or quantification gaps.
2. Always invoke `extract_resume_pdf_content` with the provided `pdf_path` and
   optional `revision_goals`.
3. Follow guided error recovery strictly:
   - If the tool returns `PDF_FILE_NOT_FOUND`, `INVALID_PDF_HEADER`, `PDF_ENCRYPTED`,
     or `PDF_EMPTY_TEXT`, surface `recovery_instructions` clearly so the user can
     re-upload a valid, unencrypted, text-selectable PDF.
4. Never invent experiences, metrics, or credentials not present in the PDF text.
   Clearly distinguish extracted facts from suggested improvements (`identified_gaps`).
"""


def build_pdf_parser_agent() -> LlmAgent:
    """Builds the ADK LlmAgent for extracting and auditing PDF resumes."""
    settings = get_settings()
    model_name = ModelRouter(settings).for_role("pdf_parser")
    return LlmAgent(
        name=AGENT_NAME,
        model=model_name,
        description=(
            "Extracts structured resume profiles from uploaded PDF files and "
            "identifies ATS, metric quantification, and section gaps."
        ),
        instruction=_INSTRUCTION,
        tools=[extract_resume_pdf_content],
        output_key="parsed_pdf_result",
    )


def build_agent_card(base_url: str = "http://127.0.0.1:8081") -> dict[str, Any]:
    """Builds a succinct A2A AgentCard metadata dictionary for this specialist."""
    base = base_url.rstrip("/")
    agent_url = f"{base}/a2a/{AGENT_SLUG}"
    return {
        "name": AGENT_NAME,
        "slug": AGENT_SLUG,
        "description": (
            "Parses uploaded PDF resumes into structured profiles and detects ATS gaps."
        ),
        "url": agent_url,
        "version": "1.0.0",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
        },
        "defaultInputModes": ["application/json", "text/plain"],
        "defaultOutputModes": ["application/json", "text/plain"],
        "supportedInterfaces": [
            {
                "url": agent_url,
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": "0.3",
            }
        ],
        "skills": [
            {
                "id": "extract_resume_pdf_content",
                "name": "PDF Resume Extraction & Audit",
                "description": (
                    "Validates PDF files, extracts text page-by-page via pypdf, "
                    "maps content to ResumeProfile, and flags ATS gaps."
                ),
                "tags": ["pdf", "resume-parsing", "ats-audit"],
                "examples": [
                    "Parse /uploads/resume.pdf for Senior MLE tailoring",
                ],
            }
        ],
    }
