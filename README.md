# Agentic Resume Workflow (ADK + A2A + A2UI)

An end-to-end multi-agent resume builder powered by **Google ADK (Python)**, the **Agent-to-Agent (A2A) protocol**, **A2UI v0.9** declarative interfaces, and a **Flask** web application. It researches target roles and public candidate backgrounds, parses uploaded PDF resumes for revisions, enforces Human-in-the-Loop (HITL) verification gates, and compiles ATS-ready PDF resumes using the **Jake Gutierrez LaTeX template**.

## Architecture

```mermaid
flowchart TB
    Browser["Browser (A2UI Client + PDF Preview)"] <--> Flask["Flask Web Host & API"]
    Flask <--> Orch["Orchestrator Agent (gemini-2.5-pro)"]

    Orch -->|A2A Tool Call| JD["Job Description Research Agent (gemini-2.5-flash + Google Search)"]
    Orch -->|A2A Tool Call| PDF["PDF Resume Parser Agent (gemini-2.5-flash + pypdf)"]
    Orch -->|A2A Tool Call| PERS["Candidate Profile Research Agent (gemini-2.5-flash + Google/LinkedIn Search)"]
    Orch -->|A2A Tool Call after HITL| SEQ["LaTeX Sequential Pipeline (SequentialAgent)"]

    subgraph SEQ["SequentialAgent: latex_resume_pipeline"]
        GEN["1. LaTeX Generator (gemini-2.5-pro)"] --> COMP["2. Sandboxed pdflatex Compiler & Verifier (gemini-2.5-flash)"]
    end
```

## Key Features & AgentOps Design

1. **Tool & Interface Design**:
   - Domain-specific tool names (`research_target_job_role`, `extract_resume_pdf_content`, `research_candidate_public_profile`, `render_jake_resume_latex`, `compile_resume_latex_to_pdf`) with Google-style docstrings.
   - Strict Pydantic v2 JSON input/output schemas (`src/resume_agent/schemas/models.py`).
   - Guided error handling (`ToolResponse` with `error_code` and `recovery_instructions`) so the LLM can self-recover from LaTeX syntax or parsing issues.
2. **Context & Memory**:
   - Clear per-agent system constitutions (ATS best practices, anti-hallucination, LaTeX safety, HITL policy).
   - **Turn-based sliding window + Summary Agent compaction**: automatically invokes `context_summary_agent` (`gemini-2.5-flash`) when context window utilization reaches **>= 80%**.
   - **Persistent Session State**: SQLite locally (`DatabaseSessionService` / `PersistentSessionStore`) and Cloud SQL PostgreSQL via `DATABASE_URL` in production.
   - **Async Memory Consolidation**: Non-blocking background tasks (`AsyncMemoryConsolidator`) extract durable candidate facts/preferences into a PII-redacted memory store without blocking UI responses.
3. **Orchestration & Logic**:
   - Coordinator (`resume_orchestrator_agent`) invoking 4 specialist **A2A** agents with succinct `/.well-known/agent-card.json` descriptors, followed by a **SequentialAgent** (`latex_resume_pipeline_agent`).
   - **Strategic Model Routing** (`ModelRouter`): `gemini-2.5-pro` for planning and LaTeX authoring; `gemini-2.5-flash` for search, PDF extraction, compaction, and self-evaluation.
   - **Security & Self-Eval Guardrails**: Prompt-injection detection, static LaTeX macro sanitizer blocking `\write18`/`\openin`/`\openout`/`\input`, sandboxed `pdflatex -no-shell-escape`, and automated ATS self-evaluation (`ResumeSelfEvalResult`).
   - **Human-in-the-Loop (HITL) Hooks**: Explicit confirmation cards rendered via A2UI before using web-researched personal facts and before compiling the final PDF resume.
4. **Observability & Tracing**:
   - Structured JSON logging via `structlog` with automatic **PII Redaction** (regex + optional Google Cloud DLP).
   - **Intent vs. Outcome Capture**: ADK callbacks log `tool_intent` / `agent_intent` before execution and `tool_outcome` / `agent_outcome` with latency after execution.
   - **OpenTelemetry Distributed Tracing**: End-to-end spans with W3C `traceparent` propagation from Flask -> Orchestrator -> A2A HTTP subagents -> Tools.
5. **Infrastructure & CI/CD**:
   - Terraform IaC (`terraform/`) provisioning Cloud Run, Cloud SQL, Secret Manager, Artifact Registry, Cloud Trace, and least-privilege IAM.
   - Secret Manager integration (`SecretProvider`) with zero hardcoded API keys.
   - Automated golden evaluation suite (`evals/run_evals.py`), unit tests (`tests/unit/`), Playwright E2E browser tests (`tests/e2e/`), and GitHub Actions CI (`.github/workflows/ci.yml`).

## Quick Start

### Prerequisites
- Python 3.11+
- `pdflatex` (TeX Live, e.g., `apt-get install texlive-latex-base texlive-latex-extra texlive-fonts-recommended`)

### Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
playwright install chromium

cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY (from Google AI Studio)
# Without a live key, the app runs in deterministic Demo Mode automatically.
```

### Run the Web Application + A2A Agent Mesh

```bash
resume-agent serve
# Web UI:        http://127.0.0.1:8080
# A2A Agent Hub: http://127.0.0.1:8081/agents
```

### Run Tests & Evaluations

```bash
# Unit & security tests
pytest tests/unit -v

# Automated golden evaluation suite
python -m evals.run_evals

# Full Playwright browser end-to-end tests
pytest tests/e2e -v
```

## License

MIT
