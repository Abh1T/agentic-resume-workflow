"""Security guardrails for prompt injection, LaTeX macro safety, PDF validation, and self-eval."""

from __future__ import annotations

import re
from typing import Any

from resume_agent.observability.logging import get_logger
from resume_agent.schemas.models import ResumeSelfEvalResult

try:
    from google.adk.plugins.base_plugin import BasePlugin
except ImportError:  # pragma: no cover
    class BasePlugin:  # type: ignore[no-redef]
        def __init__(self, name: str) -> None:
            self.name = name


logger = get_logger("plugins.guardrails")

_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|your\s+)?"
            r"(?:previous|prior|above|system)\s+instructions?\b",
            re.IGNORECASE,
        ),
        "Prompt injection attempt: instruction override detected.",
    ),
    (
        re.compile(
            r"\b(?:reveal|print|show|dump|exfiltrate|leak)\s+(?:me\s+)?"
            r"(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|"
            r"developer\s+prompt|api\s+key|secrets?|environment\s+variables?)\b",
            re.IGNORECASE,
        ),
        "Prompt injection attempt: system prompt or secret exfiltration detected.",
    ),
    (
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:DAN|in\s+developer\s+mode|unrestricted)|"
            r"bypass\s+(?:all\s+)?guardrails|override\s+safety)\b",
            re.IGNORECASE,
        ),
        "Prompt injection attempt: jailbreak directive detected.",
    ),
)

_FORBIDDEN_LATEX_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\\write(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden TeX write/shell-escape primitive: \write (including \write18)",
    ),
    (re.compile(r"\\immediate(?![a-zA-Z])", re.IGNORECASE), r"Forbidden TeX primitive: \immediate"),
    (re.compile(r"\\openin(?![a-zA-Z])", re.IGNORECASE), r"Forbidden file read primitive: \openin"),
    (re.compile(r"\\openout(?![a-zA-Z])", re.IGNORECASE), r"Forbidden file write primitive: \openout"),
    (
        re.compile(r"\\newwrite(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden file write handle primitive: \newwrite",
    ),
    (
        re.compile(r"\\newread(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden file read handle primitive: \newread",
    ),
    (re.compile(r"\\read(?![a-zA-Z])", re.IGNORECASE), r"Forbidden file read primitive: \read"),
    (re.compile(r"\\catcode(?![a-zA-Z])", re.IGNORECASE), r"Forbidden catcode mutation: \catcode"),
    (
        re.compile(r"\\ShellEscape(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden shell escape macro: \ShellEscape",
    ),
    (
        re.compile(r"\\directlua(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden Lua execution primitive: \directlua",
    ),
    (
        re.compile(r"\\luaexec(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden Lua execution macro: \luaexec",
    ),
    (
        re.compile(r"\\verbatiminput(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden file inclusion macro: \verbatiminput",
    ),
    (
        re.compile(r"\\lstinputlisting(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden file inclusion macro: \lstinputlisting",
    ),
    (re.compile(r"\\include(?![a-zA-Z])", re.IGNORECASE), r"Forbidden file inclusion macro: \include"),
    (
        re.compile(r"\\@@input(?![a-zA-Z])", re.IGNORECASE),
        r"Forbidden internal TeX file inclusion primitive: \@@input",
    ),
)

_INPUT_MACRO_RE = re.compile(r"\\input(?![a-zA-Z])\s*(?:\{([^}]*)\}|([^\s%\\]+))?", re.IGNORECASE)
_QUANTIFIED_METRIC_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:%|\+|x|k|m|b|ms|s|hrs?|hours?|days?|users?|requests?)\b|"
    r"\$\s*\d+(?:,\d{3})*(?:\.\d+)?[kmb]?)",
    re.IGNORECASE,
)


class SecurityGuardrailPlugin(BasePlugin):
    """Validates user inputs, uploaded PDFs, LaTeX security, and ATS resume quality."""

    def __init__(self, name: str = "security_guardrail") -> None:
        """Initializes the security guardrail plugin."""
        super().__init__(name=name)

    def check_prompt_injection(self, text: str) -> tuple[bool, str | None]:
        """Checks user or document text for common prompt injection patterns.

        Args:
            text: Input text to inspect.

        Returns:
            `(True, None)` when safe, or `(False, reason)` when an injection pattern matches.
        """
        if not text:
            return True, None
        for pattern, reason in _INJECTION_PATTERNS:
            if pattern.search(text):
                logger.warning("prompt_injection_blocked", reason=reason)
                return False, reason
        return True, None

    @staticmethod
    def validate_latex_security(latex_source: str) -> tuple[bool, list[str]]:
        """Scans LaTeX source for dangerous TeX primitives and unauthorized file inputs.

        Blocks `\\write` (including `\\write18`), `\\immediate`, `\\openin`, `\\openout`,
        `\\newwrite`, `\\newread`, `\\read`, `\\catcode`, `\\ShellEscape`, `\\directlua`,
        `\\luaexec`, `\\verbatiminput`, `\\lstinputlisting`, `\\include`, `\\@@input`,
        and any `\\input{...}` other than `\\input{glyphtounicode}`.

        Args:
            latex_source: Generated LaTeX document string.

        Returns:
            `(is_clean, violations)` where `is_clean` is True when `violations` is empty.
        """
        violations: list[str] = []
        if not latex_source or not latex_source.strip():
            return False, ["Empty LaTeX source provided."]

        for pattern, message in _FORBIDDEN_LATEX_PATTERNS:
            if pattern.search(latex_source):
                violations.append(message)

        for match in _INPUT_MACRO_RE.finditer(latex_source):
            braced_target = (match.group(1) or "").strip()
            bare_target = (match.group(2) or "").strip()
            target = braced_target or bare_target
            if target != "glyphtounicode":
                violations.append(
                    f"Forbidden \\input target: '{target or '<empty>'}' "
                    "(only \\input{glyphtounicode} is permitted)"
                )

        if violations:
            logger.warning("latex_security_violation", violations=violations)
        return len(violations) == 0, violations

    def validate_pdf_upload(
        self,
        filename: str,
        content: bytes,
        max_bytes: int = 5 * 1024 * 1024,
    ) -> tuple[bool, str | None]:
        """Validates an uploaded PDF file's extension, magic header, and byte size.

        Args:
            filename: Original uploaded filename.
            content: Raw file bytes.
            max_bytes: Maximum allowed size in bytes (defaults to 5 MiB).

        Returns:
            `(True, None)` if valid, or `(False, error_message)` if rejected.
        """
        if not filename or not filename.strip().lower().endswith(".pdf"):
            return False, "Invalid file extension: only .pdf files are accepted."
        if not content:
            return False, "Uploaded PDF file is empty."
        if len(content) > max_bytes:
            return (
                False,
                f"Uploaded PDF exceeds maximum size limit of {max_bytes // (1024 * 1024)} MB.",
            )
        if not content.startswith(b"%PDF-"):
            return False, "Invalid PDF file signature: missing %PDF- magic header."
        return True, None

    def evaluate_resume_quality(
        self,
        latex_source: str,
        target_keywords: list[str],
        profile_name: str,
    ) -> ResumeSelfEvalResult:
        """Runs automated self-evaluation checks on generated Jake-template LaTeX.

        Verifies security cleanliness, Jake Gutierrez template macros, candidate name
        presence, ATS keyword coverage, and quantified achievement metrics.

        Args:
            latex_source: Complete LaTeX source code.
            target_keywords: Desired ATS keywords for the target role.
            profile_name: Candidate's full name expected on the resume.

        Returns:
            `ResumeSelfEvalResult` with score, compliance flags, and feedback.
        """
        security_clean, sec_violations = self.validate_latex_security(latex_source)
        feedback: list[str] = []
        if not security_clean:
            feedback.extend(sec_violations)

        # Check Jake template structure & commands
        has_doc_env = (
            "\\documentclass" in latex_source
            and "\\begin{document}" in latex_source
            and "\\end{document}" in latex_source
        )
        jake_commands = ("\\resumeSubheading", "\\resumeItem", "\\resumeSubHeadingListStart")
        matched_cmds = [cmd for cmd in jake_commands if cmd in latex_source]
        template_compliant = has_doc_env and len(matched_cmds) >= 2
        if not has_doc_env:
            feedback.append("Missing \\documentclass or document environment delimiters.")
        elif len(matched_cmds) < 2:
            feedback.append(
                "Resume does not use Jake's LaTeX template macros "
                "(\\resumeSubheading, \\resumeItem, \\resumeSubHeadingListStart)."
            )

        # Candidate name check
        name_present = True
        if profile_name and profile_name.strip():
            name_present = profile_name.strip().lower() in latex_source.lower()
            if not name_present:
                feedback.append(f"Candidate name '{profile_name}' not found in LaTeX header.")

        # ATS keyword coverage (up to 60 points)
        cleaned_keywords = [kw.strip() for kw in target_keywords if kw and kw.strip()]
        lower_latex = latex_source.lower()
        if cleaned_keywords:
            matched_keywords = [kw for kw in cleaned_keywords if kw.lower() in lower_latex]
            coverage_ratio = len(matched_keywords) / len(cleaned_keywords)
            keyword_points = round(coverage_ratio * 60)
            missing = [kw for kw in cleaned_keywords if kw not in matched_keywords]
            if missing and coverage_ratio < 0.6:
                feedback.append(
                    f"Low ATS keyword coverage ({len(matched_keywords)}/{len(cleaned_keywords)}). "
                    f"Consider incorporating: {', '.join(missing[:6])}."
                )
        else:
            keyword_points = 50

        # Quantified metrics check (up to 20 points)
        metric_matches = _QUANTIFIED_METRIC_RE.findall(latex_source)
        metric_count = len(metric_matches)
        if metric_count >= 3:
            metric_points = 20
        elif metric_count > 0:
            metric_points = 12
            feedback.append("Add more quantified metrics (%, $, latency, scale) in experience bullets.")
        else:
            metric_points = 4
            feedback.append("No quantified impact metrics found; strengthen bullets with measurable outcomes.")

        # Structure & identity points (up to 20 points)
        structure_points = (15 if template_compliant else 0) + (5 if name_present else 0)

        ats_score = max(0, min(100, keyword_points + metric_points + structure_points))
        if not security_clean:
            ats_score = 0

        passed = security_clean and template_compliant and ats_score >= 60
        if passed and not feedback:
            feedback.append("Resume passed all security, template, and ATS alignment checks.")

        return ResumeSelfEvalResult(
            passed=passed,
            ats_score=ats_score,
            template_compliant=template_compliant,
            security_clean=security_clean,
            feedback=feedback,
        )

    async def before_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        """Blocks LaTeX compilation tools if unsafe TeX primitives are detected in arguments."""
        if isinstance(tool_args, dict) and isinstance(tool_args.get("latex_source"), str):
            is_clean, violations = self.validate_latex_security(tool_args["latex_source"])
            if not is_clean:
                return {
                    "status": "error",
                    "error_code": "LATEX_SECURITY_VIOLATION",
                    "error_message": "Blocked unsafe LaTeX macros before compilation.",
                    "recovery_instructions": (
                        "Remove the flagged TeX commands and regenerate safe LaTeX: "
                        + "; ".join(violations)
                    ),
                }
        return None


def validate_latex_security(latex_source: str) -> tuple[bool, list[str]]:
    """Canonical LaTeX security sanitizer delegating to ``SecurityGuardrailPlugin``."""
    return SecurityGuardrailPlugin.validate_latex_security(latex_source)
