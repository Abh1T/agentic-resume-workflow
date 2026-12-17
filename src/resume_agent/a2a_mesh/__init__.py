"""A2A Mesh ASGI server package for specialist agent discovery and invocation."""

from resume_agent.a2a_mesh.server import (
    SPECIALIST_SLUGS,
    create_a2a_app,
    start_a2a_server_background,
    stop_a2a_server_background,
)

__all__ = [
    "SPECIALIST_SLUGS",
    "create_a2a_app",
    "start_a2a_server_background",
    "stop_a2a_server_background",
]
