"""Tools for rendering and securely compiling Jake Gutierrez LaTeX resumes."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from pypdf import PdfReader

from resume_agent.config.settings import get_settings
from resume_agent.observability.logging import get_logger
from resume_agent.plugins.guardrails import SecurityGuardrailPlugin
from resume_agent.schemas.models import (
    LatexCompilationResult,
    ResumeProfile,
    ToolResponse,
)

logger = get_logger("tools.latex_tools")
_GUARDRAIL_PLUGIN = SecurityGuardrailPlugin()

_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "jake_resume.tex"

_LATEX_SPECIAL_CHARS: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_ESCAPE_RE = re.compile(
    "|".join(re.escape(ch) for ch in _LATEX_SPECIAL_CHARS)
)


def escape_latex(text: str) -> str:
    """Safely escapes LaTeX special characters in a single pass.

    Escapes `&`, `%`, `$`, `#`, `_`, `{`, `}`, `~`, `^`, and `\\` without
    double-escaping generated braces or backslashes.

    Args:
        text: Raw plain-text string to embed in LaTeX source.

    Returns:
        LaTeX-safe escaped string.
    """
    if not text:
        return ""
    return _LATEX_ESCAPE_RE.sub(
        lambda match: _LATEX_SPECIAL_CHARS[match.group(0)],
        str(text),
    )


def _check_latex_security(latex_source: str) -> list[str]:
    """Delegates LaTeX security scanning to the canonical SecurityGuardrailPlugin."""
    is_clean, violations = _GUARDRAIL_PLUGIN.validate_latex_security(latex_source)
    return [] if is_clean else violations


def _sanitize_url(raw_url: str, default_scheme: str = "https://") -> str:
    """Normalizes a URL for safe use inside LaTeX \\href{...}{...}."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    # Strip characters that could break out of \href{...}
    cleaned = re.sub(r"[{}\\<>\"'\s]", "", cleaned)
    if not cleaned.startswith(("http://", "https://", "mailto:")):
        cleaned = f"{default_scheme}{cleaned}"
    # Escape % and # inside URL for hyperref safety
    cleaned = cleaned.replace("%", r"\%").replace("#", r"\#")
    return cleaned


def _format_display_url(raw_url: str) -> str:
    """Formats a clean display string for contact links (strips https://www.)."""
    display = re.sub(r"^https?://(?:www\.)?", "", raw_url.strip()).rstrip("/")
    return escape_latex(display)


def _load_jake_preamble() -> str:
    """Reads the canonical Jake Gutierrez LaTeX preamble from jake_resume.tex."""
    template_text = _TEMPLATE_PATH.read_text(encoding="utf-8")
    marker = r"\begin{document}"
    if marker in template_text:
        return template_text.split(marker, 1)[0] + marker
    raise ValueError("jake_resume.tex template is missing \\begin{document} marker.")


def _parse_latex_log_errors(log_text: str, fallback_stdout: str = "") -> list[str]:
    """Extracts `! ...` compiler error messages and line context from a pdflatex log."""
    errors: list[str] = []
    lines = log_text.splitlines()
    for idx, line in enumerate(lines):
        if line.startswith("! "):
            context = [line.strip()]
            for offset in (1, 2):
                if idx + offset < len(lines) and lines[idx + offset].strip():
                    context.append(lines[idx + offset].strip())
            errors.append(" | ".join(context))
    if not errors and fallback_stdout:
        for line in fallback_stdout.splitlines():
            if line.startswith("! ") or "Fatal error" in line:
                errors.append(line.strip())
    return errors[:10]


def render_jake_resume_latex(profile_json: str) -> dict[str, Any]:
    """Populates the Jake Gutierrez LaTeX resume template from a ResumeProfile JSON string.

    Validates `profile_json` against `ResumeProfile`, escapes every dynamic field
    via `escape_latex`, builds Education, Experience, Projects, and Technical
    Skills sections using the canonical `jake_resume.tex` preamble and custom
    macros (`\\resumeSubheading`, `\\resumeProjectHeading`, `\\resumeItem`), and
    verifies no forbidden LaTeX macros are present.

    Args:
        profile_json: JSON string conforming to the `ResumeProfile` schema.

    Returns:
        Serialized `ToolResponse` dictionary with `data={"latex_source": ...}`
        on success, or `recovery_instructions` if validation or security checks fail.
    """
    if not profile_json or not profile_json.strip():
        return ToolResponse(
            status="error",
            error_code="EMPTY_PROFILE_JSON",
            error_message="profile_json argument is empty.",
            recovery_instructions=(
                "Pass a valid JSON string matching the ResumeProfile schema "
                "(full_name, email, phone, linkedin, github, education, experience, projects, skills)."
            ),
        ).model_dump()

    try:
        profile = ResumeProfile.model_validate_json(profile_json)
    except ValidationError as exc:
        return ToolResponse(
            status="error",
            error_code="INVALID_RESUME_PROFILE_JSON",
            error_message=f"ResumeProfile JSON validation failed: {exc}",
            recovery_instructions=(
                "Fix the JSON structure so it strictly matches ResumeProfile fields: "
                "`full_name` (str), `education` (list of {institution, location, degree, dates}), "
                "`experience` (list of {role, dates, organization, location, bullets}), "
                "`projects` (list of {name, technologies, dates, bullets}), and "
                "`skills` ({languages, frameworks, developer_tools, libraries}). Retry render_jake_resume_latex."
            ),
        ).model_dump()

    preamble = _load_jake_preamble()

    # Build Heading
    contact_parts: list[str] = []
    if profile.phone.strip():
        contact_parts.append(escape_latex(profile.phone.strip()))
    if profile.email.strip():
        email_clean = re.sub(
            r"^(?:mailto:\s*)+", "", profile.email.strip(), flags=re.IGNORECASE
        )
        if email_clean:
            contact_parts.append(
                f"\\href{{mailto:{_sanitize_url(email_clean, default_scheme='')}}}"
                f"{{\\underline{{{escape_latex(email_clean)}}}}}"
            )
    if profile.linkedin.strip():
        li_href = _sanitize_url(profile.linkedin)
        contact_parts.append(
            f"\\href{{{li_href}}}{{\\underline{{{_format_display_url(profile.linkedin)}}}}}"
        )
    if profile.github.strip():
        gh_href = _sanitize_url(profile.github)
        contact_parts.append(
            f"\\href{{{gh_href}}}{{\\underline{{{_format_display_url(profile.github)}}}}}"
        )

    contact_line = " $|$ ".join(contact_parts) if contact_parts else ""
    sections: list[str] = [
        preamble,
        "",
        "%----------HEADING----------",
        "\\begin{center}",
        f"    \\textbf{{\\Huge \\scshape {escape_latex(profile.full_name)}}} \\\\ \\vspace{{1pt}}",
    ]
    if contact_line:
        sections.append(f"    \\small {contact_line}")
    sections.append("\\end{center}")

    # Education
    if profile.education:
        sections.extend(["", "%-----------EDUCATION-----------", "\\section{Education}", "  \\resumeSubHeadingListStart"])
        for edu in profile.education:
            sections.extend([
                "    \\resumeSubheading",
                f"      {{{escape_latex(edu.institution)}}}{{{escape_latex(edu.location)}}}",
                f"      {{{escape_latex(edu.degree)}}}{{{escape_latex(edu.dates)}}}",
            ])
        sections.append("  \\resumeSubHeadingListEnd")

    # Experience
    if profile.experience:
        sections.extend(["", "%-----------EXPERIENCE-----------", "\\section{Experience}", "  \\resumeSubHeadingListStart"])
        for exp in profile.experience:
            sections.extend([
                "    \\resumeSubheading",
                f"      {{{escape_latex(exp.role)}}}{{{escape_latex(exp.dates)}}}",
                f"      {{{escape_latex(exp.organization)}}}{{{escape_latex(exp.location)}}}",
            ])
            if exp.bullets:
                sections.append("      \\resumeItemListStart")
                for bullet in exp.bullets:
                    sections.append(f"        \\resumeItem{{{escape_latex(bullet)}}}")
                sections.append("      \\resumeItemListEnd")
        sections.append("  \\resumeSubHeadingListEnd")

    # Projects
    if profile.projects:
        sections.extend(["", "%-----------PROJECTS-----------", "\\section{Projects}", "  \\resumeSubHeadingListStart"])
        for proj in profile.projects:
            title_part = f"\\textbf{{{escape_latex(proj.name)}}}"
            if proj.technologies.strip():
                title_part += f" $|$ \\emph{{{escape_latex(proj.technologies)}}}"
            sections.extend([
                "    \\resumeProjectHeading",
                f"      {{{title_part}}}{{{escape_latex(proj.dates)}}}",
            ])
            if proj.bullets:
                sections.append("      \\resumeItemListStart")
                for bullet in proj.bullets:
                    sections.append(f"        \\resumeItem{{{escape_latex(bullet)}}}")
                sections.append("      \\resumeItemListEnd")
        sections.append("  \\resumeSubHeadingListEnd")

    # Technical Skills
    skill_rows: list[str] = []
    skill_map = [
        ("Languages", profile.skills.languages),
        ("Frameworks", profile.skills.frameworks),
        ("Developer Tools", profile.skills.developer_tools),
        ("Libraries", profile.skills.libraries),
    ]
    for label, items in skill_map:
        cleaned_items = [escape_latex(item.strip()) for item in items if item.strip()]
        if cleaned_items:
            skill_rows.append(f"     \\textbf{{{label}}}{{: {', '.join(cleaned_items)}}}")

    if skill_rows:
        sections.extend([
            "",
            "%-----------TECHNICAL SKILLS-----------",
            "\\section{Technical Skills}",
            " \\begin{itemize}[leftmargin=0.15in, label={}]",
            "    \\small{\\item{",
            " \\\\\n".join(skill_rows),
            "    }}",
            " \\end{itemize}",
        ])

    sections.extend(["", "\\end{document}", ""])
    latex_source = "\n".join(sections)

    violations = _check_latex_security(latex_source)
    if violations:
        return ToolResponse(
            status="error",
            error_code="LATEX_SECURITY_VIOLATION",
            error_message=f"Disallowed LaTeX macros detected: {', '.join(violations)}",
            recovery_instructions=(
                "Remove all unsafe TeX primitives (\\write18, \\openin, \\openout, "
                "\\immediate, unsafe \\input) from input strings and regenerate."
            ),
        ).model_dump()

    return ToolResponse(
        status="success",
        data={"latex_source": latex_source},
    ).model_dump()


def compile_resume_latex_to_pdf(latex_source: str, output_name: str = "resume") -> dict[str, Any]:
    """Security-checks and compiles LaTeX source into a PDF artifact via pdflatex.

    First scans `latex_source` for dangerous macros (`\\write18`, `\\openin`,
    `\\openout`, `\\immediate`, unauthorized `\\input`). Then executes
    `pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error` inside an
    isolated temporary directory with restricted I/O environment variables and a
    15-second timeout. On success, copies `.pdf` and `.tex` into
    `settings.artifacts_dir` with a unique `artifact_id` and counts pages via
    `pypdf`.

    Args:
        latex_source: Complete LaTeX document source string to compile.
        output_name: Base filename prefix for generated `.pdf` and `.tex` artifacts.

    Returns:
        Serialized `ToolResponse` dictionary containing `LatexCompilationResult`
        in `data` on success, or `LATEX_SECURITY_VIOLATION` / `LATEX_COMPILE_ERROR`
        with parsed compiler error lines and `recovery_instructions` on failure.
    """
    if not latex_source or not latex_source.strip():
        return ToolResponse(
            status="error",
            error_code="EMPTY_LATEX_SOURCE",
            error_message="latex_source is empty.",
            recovery_instructions="First call render_jake_resume_latex to generate valid LaTeX source.",
        ).model_dump()

    violations = _check_latex_security(latex_source)
    if violations:
        return ToolResponse(
            status="error",
            error_code="LATEX_SECURITY_VIOLATION",
            error_message=f"Blocked unsafe LaTeX macros: {', '.join(violations)}",
            recovery_instructions=(
                f"Remove the disallowed macros ({', '.join(violations)}) from latex_source. "
                "Only \\input{glyphtounicode} is permitted; shell-escape and file-I/O macros are forbidden."
            ),
        ).model_dump()

    pdflatex_bin = shutil.which("pdflatex")
    if not pdflatex_bin:
        return ToolResponse(
            status="error",
            error_code="PDFLATEX_NOT_FOUND",
            error_message="pdflatex binary was not found on PATH.",
            recovery_instructions=(
                "Ensure TeX Live (pdflatex) is installed in the runtime container or environment."
            ),
        ).model_dump()

    settings = get_settings()
    settings.ensure_directories()
    artifacts_dir = Path(settings.artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", output_name).strip("_") or "resume"
    artifact_id = f"{safe_prefix}_{uuid.uuid4().hex[:10]}"

    sandbox_env = os.environ.copy()
    sandbox_env["TEXMF_RESTRICTED_SHELL_ESCAPE"] = "0"
    sandbox_env["openin_any"] = "p"
    sandbox_env["openout_any"] = "p"

    with tempfile.TemporaryDirectory(prefix="latex_compile_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tex_file = tmp_dir / f"{artifact_id}.tex"
        pdf_file = tmp_dir / f"{artifact_id}.pdf"
        log_file = tmp_dir / f"{artifact_id}.log"

        tex_file.write_text(latex_source, encoding="utf-8")

        cmd = [
            pdflatex_bin,
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            tex_file.name,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp_dir,
                env=sandbox_env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired:
            result = LatexCompilationResult(
                success=False,
                artifact_id=artifact_id,
                latex_source=latex_source,
                compiler_errors=["pdflatex timed out after 15 seconds."],
                recovery_instructions=(
                    "Check for infinite LaTeX macro recursion or unclosed braces and re-render via render_jake_resume_latex."
                ),
            )
            return ToolResponse(
                status="error",
                error_code="LATEX_COMPILE_TIMEOUT",
                error_message="pdflatex compilation timed out after 15 seconds.",
                data=result.model_dump(),
                recovery_instructions=result.recovery_instructions,
            ).model_dump()

        if proc.returncode != 0 or not pdf_file.exists():
            log_content = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
            parsed_errors = _parse_latex_log_errors(log_content, proc.stdout or "")
            if not parsed_errors:
                parsed_errors = [f"pdflatex exited with status {proc.returncode}."]
            recovery = (
                "Inspect the LaTeX compiler errors, fix unescaped special characters "
                "(&, %, $, #, _, {, }) or mismatched braces/macros, and call compile_resume_latex_to_pdf again."
            )
            result = LatexCompilationResult(
                success=False,
                artifact_id=artifact_id,
                latex_source=latex_source,
                compiler_errors=parsed_errors,
                recovery_instructions=recovery,
            )
            return ToolResponse(
                status="error",
                error_code="LATEX_COMPILE_ERROR",
                error_message="; ".join(parsed_errors[:3]),
                data=result.model_dump(),
                recovery_instructions=recovery,
            ).model_dump()

        dest_pdf = artifacts_dir / f"{artifact_id}.pdf"
        dest_tex = artifacts_dir / f"{artifact_id}.tex"
        shutil.copy2(pdf_file, dest_pdf)
        shutil.copy2(tex_file, dest_tex)

    try:
        page_count = len(PdfReader(str(dest_pdf)).pages)
    except Exception as exc:
        logger.warning(
            "pdf_page_count_failed",
            pdf_path=str(dest_pdf),
            error=str(exc),
        )
        page_count = 1

    success_result = LatexCompilationResult(
        success=True,
        artifact_id=artifact_id,
        pdf_path=str(dest_pdf),
        tex_path=str(dest_tex),
        page_count=page_count,
        latex_source=latex_source,
    )
    return ToolResponse(
        status="success",
        data=success_result.model_dump(),
    ).model_dump()
