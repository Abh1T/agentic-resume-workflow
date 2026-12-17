"""Command-line interface for running the ResumeCraft AI server, A2A mesh, and evals."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import uvicorn

from resume_agent.a2a_mesh.server import (
    create_a2a_app,
    start_a2a_server_background,
    stop_a2a_server_background,
)
from resume_agent.config import get_secret_provider, get_settings
from resume_agent.observability import configure_logging, configure_tracing
from resume_agent.tools.latex_tools import compile_resume_latex_to_pdf
from resume_agent.ui.app import create_app


def _resolve_port(cli_port: int | None, default_port: int) -> int:
    """Resolves bind port from CLI flag, Cloud Run ``PORT`` env var, or settings default."""
    if cli_port is not None:
        return cli_port
    env_port = os.environ.get("PORT", "").strip()
    if env_port:
        try:
            return int(env_port)
        except ValueError as exc:
            raise ValueError(f"Invalid PORT environment variable '{env_port}': {exc}") from exc
    return default_port


def _cmd_serve(args: argparse.Namespace) -> int:
    """Launches the requested runtime role (`all`, `web`, or `a2a-mesh`)."""
    settings = get_settings()
    role = (
        (getattr(args, "role", None) or os.environ.get("SERVICE_ROLE", "all"))
        .strip()
        .lower()
    )

    if role == "a2a-mesh":
        get_secret_provider().configure_runtime_credentials()
        configure_logging()
        configure_tracing()
        a2a_host = args.a2a_host or os.environ.get("A2A_HOST") or "0.0.0.0"
        a2a_port = _resolve_port(args.a2a_port, settings.a2a_port)
        settings.a2a_host = a2a_host
        settings.a2a_port = a2a_port
        print(f"[A2A Mesh] Listening on http://{a2a_host}:{a2a_port}/agents", flush=True)
        a2a_app = create_a2a_app()
        uvicorn.run(
            a2a_app,
            host=a2a_host,
            port=a2a_port,
            log_level=settings.log_level.lower(),
        )
        return 0

    if role == "web":
        flask_host = args.host or os.environ.get("FLASK_HOST") or "0.0.0.0"
        flask_port = _resolve_port(args.port, settings.flask_port)
        print(f"[Web UI]   Listening on http://{flask_host}:{flask_port}", flush=True)
        app = create_app(settings=settings)
        app.run(
            host=flask_host,
            port=flask_port,
            debug=False,
            use_reloader=False,
            threaded=True,
        )
        return 0

    if role != "all":
        print(
            f"Unsupported SERVICE_ROLE '{role}'. Expected one of: all, web, a2a-mesh.",
            file=sys.stderr,
        )
        return 2

    a2a_host = args.a2a_host or settings.a2a_host
    a2a_port = args.a2a_port or settings.a2a_port
    flask_host = args.host or settings.flask_host
    flask_port = _resolve_port(args.port, settings.flask_port)

    settings.a2a_host = a2a_host
    settings.a2a_port = a2a_port

    server, thread = start_a2a_server_background(host=a2a_host, port=a2a_port)
    print(f"[A2A Mesh] Listening on http://{a2a_host}:{a2a_port}/agents", flush=True)
    print(f"[Web UI]   Listening on http://{flask_host}:{flask_port}", flush=True)

    app = create_app(settings=settings)
    try:
        app.run(host=flask_host, port=flask_port, debug=False, use_reloader=False, threaded=True)
    finally:
        stop_a2a_server_background(server, thread)
    return 0


def _cmd_check_latex(_args: argparse.Namespace) -> int:
    """Compiles the bundled Jake Gutierrez LaTeX template as a smoke check."""
    template_path = Path(__file__).resolve().parent / "templates" / "jake_resume.tex"
    latex_source = template_path.read_text(encoding="utf-8")
    result = compile_resume_latex_to_pdf(latex_source, output_name="template_check")
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "success" else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `resume-agent` CLI."""
    parser = argparse.ArgumentParser(
        prog="resume-agent",
        description="Agentic Resume Workflow CLI (ADK + A2A + A2UI + Flask).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Run the A2A agent mesh and/or Flask A2UI web app.")
    serve_p.add_argument(
        "--role",
        choices=["all", "web", "a2a-mesh"],
        default=None,
        help="Service role to run (overrides SERVICE_ROLE env var; defaults to 'all').",
    )
    serve_p.add_argument("--host", default=None, help="Flask bind host.")
    serve_p.add_argument("--port", type=int, default=None, help="Flask bind port.")
    serve_p.add_argument("--a2a-host", default=None, help="A2A mesh bind host.")
    serve_p.add_argument("--a2a-port", type=int, default=None, help="A2A mesh bind port.")
    serve_p.set_defaults(func=_cmd_serve)

    check_p = sub.add_parser("check-latex", help="Verify pdflatex compiles Jake's template.")
    check_p.set_defaults(func=_cmd_check_latex)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
