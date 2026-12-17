"""Plugins package: Intent/Outcome logging, security guardrails, and HITL gates."""

from resume_agent.plugins.guardrails import SecurityGuardrailPlugin
from resume_agent.plugins.hitl import HIGH_STAKES_ACTIONS, HITLManager, get_hitl_manager
from resume_agent.plugins.intent_outcome import IntentOutcomePlugin

__all__ = [
    "HIGH_STAKES_ACTIONS",
    "HITLManager",
    "IntentOutcomePlugin",
    "SecurityGuardrailPlugin",
    "get_hitl_manager",
]
