"""Candidate Public Profile Research Specialist ADK agent and A2A AgentCard."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent

from resume_agent.config.settings import ModelRouter, get_settings
from resume_agent.tools.profile_search_tools import research_candidate_public_profile

AGENT_SLUG = "candidate_research"
AGENT_NAME = "candidate_profile_research_agent"

_INSTRUCTION = """You are the Candidate Public Profile & LinkedIn Research Specialist Agent.

CONSTITUTION & OPERATING RULES:
1. Your mission is to research a candidate's public web footprint (LinkedIn,
   GitHub, portfolio sites, public talks/articles) when they do not have an
   uploaded resume or want to enrich their draft.
2. Always invoke `research_candidate_public_profile` with `person_name` and any
   available `context_hint` or `linkedin_url`.
3. MANDATORY HUMAN-IN-THE-LOOP GUARDRAIL:
   - Public web inference can contain ambiguity (name collisions, outdated dates)
     and in demo mode returns clearly-marked synthetic placeholders.
   - Always surface `confidence_notes` and explicitly instruct the orchestrator
     to request user confirmation/edits before compiling a final resume PDF.
4. Never fabricate phone numbers, email addresses, or private PII.
"""


def build_candidate_research_agent() -> LlmAgent:
    """Builds the ADK LlmAgent for researching a candidate's public web/LinkedIn profile."""
    settings = get_settings()
    model_name = ModelRouter(settings).for_role("candidate_research")
    return LlmAgent(
        name=AGENT_NAME,
        model=model_name,
        description=(
            "Researches a candidate's public LinkedIn and web footprint to synthesize "
            "a draft ResumeProfile with explicit human-verification notes."
        ),
        instruction=_INSTRUCTION,
        tools=[research_candidate_public_profile],
        output_key="candidate_research_result",
    )


def build_agent_card(base_url: str = "http://127.0.0.1:8081") -> dict[str, Any]:
    """Builds a succinct A2A AgentCard metadata dictionary for this specialist."""
    base = base_url.rstrip("/")
    agent_url = f"{base}/a2a/{AGENT_SLUG}"
    return {
        "name": AGENT_NAME,
        "slug": AGENT_SLUG,
        "description": (
            "Searches public web and LinkedIn profiles to draft candidate resume data "
            "with verification notes."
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
                "id": "research_candidate_public_profile",
                "name": "Candidate Public Web & LinkedIn Discovery",
                "description": (
                    "Synthesizes a draft ResumeProfile and Gemini summary from public "
                    "sources with mandatory confidence/verification notes."
                ),
                "tags": ["candidate-research", "linkedin", "hitl-verification"],
                "examples": [
                    "Research Jane Doe, Staff ML Engineer at Acme, linkedin.com/in/janedoe",
                ],
            }
        ],
    }
