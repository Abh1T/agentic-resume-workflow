"""Job Description Research Specialist ADK agent and A2A AgentCard."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent

from resume_agent.config.settings import ModelRouter, get_settings
from resume_agent.tools.job_search_tools import research_target_job_role

AGENT_SLUG = "job_description"
AGENT_NAME = "job_description_research_agent"

_INSTRUCTION = """You are the Job Description & ATS Research Specialist Agent.

CONSTITUTION & OPERATING RULES:
1. Your sole mission is to analyze target roles, companies, seniority expectations,
   core responsibilities, required technical skills, and high-signal ATS keywords.
2. Always invoke `research_target_job_role` with the user's `job_title`, optional
   `company`, `seniority`, and any pasted `job_description_text`.
3. Inspect the returned ToolResponse:
   - If `status == "error"`, read `recovery_instructions` and either correct the
     arguments and retry or clearly explain what missing input is needed.
   - If `status == "success"`, summarize the findings clearly in structured form
     so the orchestrator can tailor resume bullets and skills accurately.
4. Never fabricate job requirements that contradict a user-provided job description.
   Prioritize terminology directly grounded in the JD and verified search results.
"""


def build_job_description_agent() -> LlmAgent:
    """Builds the ADK LlmAgent for job role and ATS keyword research."""
    settings = get_settings()
    model_name = ModelRouter(settings).for_role("job_research")

    return LlmAgent(
        name=AGENT_NAME,
        model=model_name,
        description=(
            "Researches target job roles, company engineering expectations, "
            "required technical skills, and ATS optimization keywords."
        ),
        instruction=_INSTRUCTION,
        tools=[research_target_job_role],
        output_key="job_research_result",
    )


def build_agent_card(base_url: str = "http://127.0.0.1:8081") -> dict[str, Any]:
    """Builds a succinct A2A AgentCard metadata dictionary for this specialist."""
    base = base_url.rstrip("/")
    agent_url = f"{base}/a2a/{AGENT_SLUG}"
    return {
        "name": AGENT_NAME,
        "slug": AGENT_SLUG,
        "description": (
            "Researches target job descriptions, company expectations, and ATS keywords."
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
                "id": "research_target_job_role",
                "name": "Target Job Role & ATS Research",
                "description": (
                    "Analyzes target job title, company, seniority, and optional JD text "
                    "to output core responsibilities, required skills, ATS keywords, and tailoring advice."
                ),
                "tags": ["job-research", "ats", "keywords", "google-search"],
                "examples": [
                    "Research Senior Backend Engineer at Stripe",
                    "Extract ATS keywords from this Staff ML Engineer job description",
                ],
            }
        ],
    }
