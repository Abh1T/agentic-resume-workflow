"""Exported ADK agent builders and A2A AgentCard constructors."""

from typing import Any

from resume_agent.agents.candidate_research_agent import (
    build_agent_card as build_candidate_research_agent_card,
)
from resume_agent.agents.candidate_research_agent import build_candidate_research_agent
from resume_agent.agents.job_description_agent import (
    build_agent_card as build_job_description_agent_card,
)
from resume_agent.agents.job_description_agent import build_job_description_agent
from resume_agent.agents.latex_pipeline_agent import (
    build_agent_card as build_latex_pipeline_agent_card,
)
from resume_agent.agents.latex_pipeline_agent import (
    build_latex_compiler_agent,
    build_latex_generator_agent,
    build_latex_pipeline_agent,
)
from resume_agent.agents.orchestrator_agent import (
    build_orchestrator_agent,
    build_remote_a2a_subagents,
    delegate_candidate_research_a2a,
    delegate_job_research_a2a,
    delegate_latex_pipeline_a2a,
    delegate_pdf_parser_a2a,
)
from resume_agent.agents.pdf_parser_agent import build_agent_card as build_pdf_parser_agent_card
from resume_agent.agents.pdf_parser_agent import build_pdf_parser_agent
from resume_agent.agents.summary_agent import build_summary_agent, summarize_turns


def build_all_agent_cards(base_url: str = "http://127.0.0.1:8081") -> dict[str, dict[str, Any]]:
    """Returns a registry mapping specialist slugs to their A2A AgentCard dicts."""
    return {
        "job_description": build_job_description_agent_card(base_url),
        "pdf_parser": build_pdf_parser_agent_card(base_url),
        "candidate_research": build_candidate_research_agent_card(base_url),
        "latex_pipeline": build_latex_pipeline_agent_card(base_url),
    }


__all__ = [
    "build_all_agent_cards",
    "build_candidate_research_agent",
    "build_candidate_research_agent_card",
    "build_job_description_agent",
    "build_job_description_agent_card",
    "build_latex_compiler_agent",
    "build_latex_generator_agent",
    "build_latex_pipeline_agent",
    "build_latex_pipeline_agent_card",
    "build_orchestrator_agent",
    "build_pdf_parser_agent",
    "build_pdf_parser_agent_card",
    "build_remote_a2a_subagents",
    "build_summary_agent",
    "delegate_candidate_research_a2a",
    "delegate_job_research_a2a",
    "delegate_latex_pipeline_a2a",
    "delegate_pdf_parser_a2a",
    "summarize_turns",
]
