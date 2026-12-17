"""Tools for extracting and structuring existing resume PDFs using pypdf."""

from __future__ import annotations

import base64
import binascii
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from resume_agent.config.settings import get_settings
from resume_agent.observability.logging import get_logger
from resume_agent.schemas.models import (
    EducationEntry,
    ExperienceEntry,
    ParsedResumeOutput,
    ProjectEntry,
    ResumeProfile,
    TechnicalSkills,
    ToolResponse,
)

logger = get_logger("tools.pdf_parser_tools")
_MAX_PDF_BYTES = 5 * 1024 * 1024
_SENSITIVE_SYSTEM_ROOTS = (
    Path("/etc"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
    Path("/root"),
    Path("/boot"),
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})")
_LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?", re.IGNORECASE)
_GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+/?", re.IGNORECASE)

_SECTION_HEADERS = {
    "education": {"education", "academic background", "academics"},
    "experience": {"experience", "work experience", "professional experience", "employment"},
    "projects": {"projects", "selected projects", "technical projects", "personal projects"},
    "skills": {"skills", "technical skills", "skills & technologies", "technologies"},
}


def _detect_section(line: str) -> str | None:
    """Returns canonical section key if a line matches a known resume heading."""
    normalized = re.sub(r"[^a-z\s&]", "", line.strip().lower()).strip()
    for section, aliases in _SECTION_HEADERS.items():
        if normalized in aliases:
            return section
    return None


def _split_sections(lines: list[str]) -> dict[str, list[str]]:
    """Splits resume lines into header + canonical sections."""
    sections: dict[str, list[str]] = {
        "header": [],
        "education": [],
        "experience": [],
        "projects": [],
        "skills": [],
    }
    current = "header"
    for line in lines:
        detected = _detect_section(line)
        if detected:
            current = detected
            continue
        sections[current].append(line)
    return sections


def _parse_education(lines: list[str]) -> list[EducationEntry]:
    """Heuristically parses education lines into EducationEntry records."""
    entries: list[EducationEntry] = []
    date_re = re.compile(
        r"((?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{4}.*|\d{4}\s*[-–—]+\s*(?:\d{4}|Present))",
        re.IGNORECASE,
    )
    i = 0
    while i < len(lines):
        line = lines[i]
        if len(line) < 3:
            i += 1
            continue
        date_match = date_re.search(line)
        dates = date_match.group(1).strip() if date_match else ""
        institution = date_re.sub("", line).strip(" |,-")
        degree = "Bachelor of Science in Computer Science"
        location = ""
        if i + 1 < len(lines) and not _detect_section(lines[i + 1]):
            next_line = lines[i + 1]
            next_date = date_re.search(next_line)
            if next_date and not dates:
                dates = next_date.group(1).strip()
            degree_clean = date_re.sub("", next_line).strip(" |,-")
            if degree_clean:
                degree = degree_clean
            i += 2
        else:
            i += 1
        if institution:
            entries.append(
                EducationEntry(
                    institution=institution,
                    location=location,
                    degree=degree,
                    dates=dates or "2019 -- 2023",
                )
            )
    return entries[:4]


def _parse_experience(lines: list[str]) -> list[ExperienceEntry]:
    """Heuristically parses work experience lines into ExperienceEntry records."""
    entries: list[ExperienceEntry] = []
    current_entry: ExperienceEntry | None = None
    date_re = re.compile(
        r"((?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{4}\s*[-–—]+\s*(?:Present|(?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{4})|\d{4}\s*[-–—]+\s*(?:\d{4}|Present))",
        re.IGNORECASE,
    )

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        is_bullet = line.startswith(("•", "-", "*", "◦", "▪"))
        if is_bullet:
            bullet_text = line.lstrip("•-*◦▪ ").strip()
            if current_entry is None:
                current_entry = ExperienceEntry(
                    role="Software Engineer",
                    dates="",
                    organization="Previous Employer",
                    bullets=[],
                )
            if bullet_text:
                current_entry.bullets.append(bullet_text)
            continue

        date_match = date_re.search(line)
        if date_match or current_entry is None or len(current_entry.bullets) > 0:
            if current_entry is not None:
                entries.append(current_entry)
            dates = date_match.group(1).strip() if date_match else "2022 -- Present"
            clean_title = date_re.sub("", line).strip(" |,-")
            parts = [p.strip() for p in re.split(r"\s+[|@–—-]\s+", clean_title) if p.strip()]
            role = parts[0] if parts else clean_title or "Software Engineer"
            org = parts[1] if len(parts) > 1 else "Technology Organization"
            current_entry = ExperienceEntry(
                role=role,
                dates=dates,
                organization=org,
                location="",
                bullets=[],
            )
        else:
            if current_entry.organization == "Technology Organization":
                current_entry.organization = line
            else:
                current_entry.bullets.append(line)

    if current_entry is not None:
        entries.append(current_entry)
    return entries[:6]


def _parse_projects(lines: list[str]) -> list[ProjectEntry]:
    """Heuristically parses project lines into ProjectEntry records."""
    entries: list[ProjectEntry] = []
    current_proj: ProjectEntry | None = None
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("•", "-", "*", "◦", "▪")):
            bullet = line.lstrip("•-*◦▪ ").strip()
            if current_proj is None:
                current_proj = ProjectEntry(name="Technical Project", technologies="Python", bullets=[])
            if bullet:
                current_proj.bullets.append(bullet)
        else:
            if current_proj is not None:
                entries.append(current_proj)
            parts = [p.strip() for p in line.split("|", 1)]
            name = parts[0]
            tech = parts[1] if len(parts) > 1 else "Python, Docker, SQL"
            current_proj = ProjectEntry(name=name, technologies=tech, dates="", bullets=[])
    if current_proj is not None:
        entries.append(current_proj)
    return entries[:5]


def _parse_skills(lines: list[str], full_text: str) -> TechnicalSkills:
    """Extracts categorized technical skills from skills section or full resume text."""
    joined = " ".join(lines) if lines else full_text
    lowered = joined.lower()

    def _pick(candidates: list[str]) -> list[str]:
        return [c for c in candidates if c.lower() in lowered]

    languages = _pick(["Python", "Java", "Go", "C++", "C", "TypeScript", "JavaScript", "SQL", "Rust", "R"])
    frameworks = _pick(["FastAPI", "Flask", "React", "Next.js", "Django", "Node.js", "Spring Boot", "PyTorch", "TensorFlow"])
    tools = _pick(["Git", "Docker", "Kubernetes", "Terraform", "GCP", "AWS", "PostgreSQL", "Redis", "CI/CD"])
    libraries = _pick(["pandas", "NumPy", "Pydantic", "SQLAlchemy", "Playwright", "OpenTelemetry"])

    return TechnicalSkills(
        languages=languages,
        frameworks=frameworks,
        developer_tools=tools,
        libraries=libraries,
    )


def _identify_gaps(
    profile: ResumeProfile,
    raw_text: str,
    revision_goals: str,
) -> list[str]:
    """Identifies ATS, quantification, and structural gaps in the parsed resume."""
    gaps: list[str] = []
    if not profile.linkedin:
        gaps.append("Missing LinkedIn profile URL in the contact header.")
    if not profile.github:
        gaps.append("Missing GitHub portfolio URL for technical verification.")
    if not profile.experience:
        gaps.append("No clearly delimited Experience section detected; verify section headings.")
    else:
        all_bullets = [b for exp in profile.experience for b in exp.bullets]
        quantified = [b for b in all_bullets if re.search(r"\d+%|\$\d+|\d+x|\d+\s*(?:ms|s|users|req|qps)", b, re.IGNORECASE)]
        if all_bullets and len(quantified) < max(1, len(all_bullets) // 2):
            gaps.append(
                "Fewer than half of Experience bullets contain quantified metrics (add %, latency, revenue, or scale numbers)."
            )
    if not any([
        profile.skills.languages,
        profile.skills.frameworks,
        profile.skills.developer_tools,
        profile.skills.libraries,
    ]):
        gaps.append("Technical Skills are not grouped into ATS-friendly categories (Languages, Frameworks, Tools, Libraries).")
    if len(raw_text) < 350:
        gaps.append("Extracted text is very short; verify the PDF is text-based rather than a flattened scan.")
    if revision_goals.strip():
        gaps.append(f"Align existing bullets and keywords with stated revision goal: {revision_goals.strip()}")
    return gaps


def _is_relative_to(path: Path, root: Path) -> bool:
    """Returns True if `path` is equal to or nested beneath `root`."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _validate_pdf_path(raw_pdf_path: str) -> tuple[Path | None, dict[str, Any] | None]:
    """Enforces traversal and root allowlist checks on a filesystem PDF path."""
    cleaned = raw_pdf_path.strip()
    raw_obj = Path(cleaned)
    expanded = raw_obj.expanduser()

    if ".." in raw_obj.parts or ".." in expanded.parts:
        logger.warning("pdf_path_traversal_rejected", pdf_path=cleaned)
        return None, ToolResponse(
            status="error",
            error_code="PDF_PATH_NOT_ALLOWED",
            error_message=f"Path traversal ('..') is not allowed in pdf_path: {cleaned}",
            recovery_instructions=(
                "Provide a clean path without '..' inside the workspace, artifacts directory, "
                "or temporary directory, or pass `pdf_base64`."
            ),
        ).model_dump()

    resolved = expanded.resolve(strict=False)
    temp_root = Path(tempfile.gettempdir()).resolve()
    artifacts_root = Path(get_settings().artifacts_dir).resolve()
    cwd_root = Path.cwd().resolve()

    allowed_roots: list[Path] = [temp_root, artifacts_root, cwd_root]
    for env_key in ("PYTEST_DEBUG_TEMPROOT", "TMPDIR"):
        env_val = os.environ.get(env_key)
        if env_val:
            allowed_roots.append(Path(env_val).resolve())
    unique_allowed_roots = list(dict.fromkeys(allowed_roots))

    ssh_root = (Path.home() / ".ssh").resolve()
    sensitive_roots = [*_SENSITIVE_SYSTEM_ROOTS, ssh_root]
    var_root = Path("/var")

    for candidate in (expanded, resolved):
        for bad_root in sensitive_roots:
            if _is_relative_to(candidate, bad_root):
                logger.warning("pdf_path_sensitive_root_rejected", pdf_path=str(candidate))
                return None, ToolResponse(
                    status="error",
                    error_code="PDF_PATH_NOT_ALLOWED",
                    error_message=f"Access to restricted system path is denied: {cleaned}",
                    recovery_instructions=(
                        "Only PDFs inside the temporary directory, artifacts directory, or current "
                        "working directory are permitted. Pass `pdf_base64` or move the file into "
                        "an allowed directory."
                    ),
                ).model_dump()

        if _is_relative_to(candidate, var_root) and not _is_relative_to(resolved, temp_root):
            logger.warning("pdf_path_var_root_rejected", pdf_path=str(candidate))
            return None, ToolResponse(
                status="error",
                error_code="PDF_PATH_NOT_ALLOWED",
                error_message=f"Access to restricted /var path is denied: {cleaned}",
                recovery_instructions=(
                    "Only PDFs inside the temporary directory, artifacts directory, or current "
                    "working directory are permitted. Pass `pdf_base64` or move the file into "
                    "an allowed directory."
                ),
            ).model_dump()

    if not any(_is_relative_to(resolved, root) for root in unique_allowed_roots):
        logger.warning("pdf_path_outside_allowed_roots", resolved_path=str(resolved))
        return None, ToolResponse(
            status="error",
            error_code="PDF_PATH_NOT_ALLOWED",
            error_message=f"PDF path '{cleaned}' is outside allowed directories.",
            recovery_instructions=(
                "Only files under the system temp directory, configured `artifacts_dir`, "
                "or current working directory are permitted. Pass `pdf_base64` or provide a path "
                "within an allowed directory."
            ),
        ).model_dump()

    return resolved, None


def _decode_pdf_base64(pdf_base64: str) -> tuple[bytes | None, dict[str, Any] | None]:
    """Safely decodes base64 PDF bytes enforcing a 5 MB cap and %PDF- magic header."""
    raw_b64 = pdf_base64.strip()
    if raw_b64.startswith("data:") and "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1].strip()
    compact_b64 = re.sub(r"\s+", "", raw_b64)

    if len(compact_b64) > ((_MAX_PDF_BYTES * 4) // 3) + 16:
        return None, ToolResponse(
            status="error",
            error_code="PDF_TOO_LARGE",
            error_message="Base64 PDF payload exceeds the maximum 5 MB size limit.",
            recovery_instructions="Upload a compressed PDF smaller than 5 MB and retry.",
        ).model_dump()

    try:
        pdf_bytes = base64.b64decode(compact_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        return None, ToolResponse(
            status="error",
            error_code="INVALID_PDF_BASE64",
            error_message=f"Invalid pdf_base64 payload: {exc}",
            recovery_instructions="Ensure pdf_base64 is a valid base64-encoded PDF stream and retry.",
        ).model_dump()

    if not pdf_bytes:
        return None, ToolResponse(
            status="error",
            error_code="PDF_EMPTY_FILE",
            error_message="Decoded PDF payload is empty.",
            recovery_instructions="Provide a non-empty base64-encoded PDF resume.",
        ).model_dump()

    if len(pdf_bytes) > _MAX_PDF_BYTES:
        return None, ToolResponse(
            status="error",
            error_code="PDF_TOO_LARGE",
            error_message="Decoded PDF exceeds the maximum 5 MB size limit.",
            recovery_instructions="Upload a PDF smaller than 5 MB and retry.",
        ).model_dump()

    if not pdf_bytes.startswith(b"%PDF-"):
        return None, ToolResponse(
            status="error",
            error_code="INVALID_PDF_HEADER",
            error_message="Decoded base64 payload does not start with a valid %PDF- signature.",
            recovery_instructions=(
                "Confirm the uploaded file is a genuine PDF (not HTML, DOCX, or corrupted bytes) "
                "and ask the user to re-export as a standard PDF."
            ),
        ).model_dump()

    return pdf_bytes, None


def _parse_pdf_file(
    path: Path,
    source_filename: str,
    revision_goals: str,
) -> dict[str, Any]:
    """Reads and extracts structured resume sections from a validated PDF file on disk."""
    if not path.exists() or not path.is_file():
        return ToolResponse(
            status="error",
            error_code="PDF_FILE_NOT_FOUND",
            error_message=f"PDF file does not exist at path: {path}",
            recovery_instructions=(
                "Verify the uploaded file path on disk or ask the user to re-upload the PDF."
            ),
        ).model_dump()

    try:
        with path.open("rb") as fh:
            header = fh.read(5)
    except OSError as exc:
        return ToolResponse(
            status="error",
            error_code="PDF_READ_PERMISSION_ERROR",
            error_message=f"Cannot read PDF file: {exc}",
            recovery_instructions="Check file permissions and ensure the uploaded PDF is readable.",
        ).model_dump()

    if header != b"%PDF-":
        return ToolResponse(
            status="error",
            error_code="INVALID_PDF_HEADER",
            error_message=f"File '{source_filename}' does not start with a valid %PDF- signature.",
            recovery_instructions=(
                "Confirm the uploaded file is a genuine PDF (not HTML, DOCX, or corrupted bytes) "
                "and ask the user to re-export as a standard PDF."
            ),
        ).model_dump()

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            return ToolResponse(
                status="error",
                error_code="PDF_ENCRYPTED",
                error_message=f"PDF '{source_filename}' is password-protected or encrypted.",
                recovery_instructions=(
                    "Ask the user to export an unencrypted copy of their resume PDF and upload it again."
                ),
            ).model_dump()

        pages_text: list[str] = []
        for page in reader.pages:
            pages_text.append(page.extract_text() or "")
    except PdfReadError as exc:
        return ToolResponse(
            status="error",
            error_code="PDF_CORRUPT",
            error_message=f"Failed to parse PDF structure: {exc}",
            recovery_instructions=(
                "Ask the user to re-save or print the resume to a fresh PDF and re-upload."
            ),
        ).model_dump()
    except Exception as exc:
        logger.exception("pdf_parse_unexpected_error", path=str(path), error=str(exc))
        return ToolResponse(
            status="error",
            error_code="PDF_PARSE_ERROR",
            error_message=f"Unexpected error reading PDF '{source_filename}': {exc}",
            recovery_instructions="Re-upload a clean text-selectable PDF or paste the resume text directly.",
        ).model_dump()

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        return ToolResponse(
            status="error",
            error_code="PDF_EMPTY_TEXT",
            error_message=f"PDF '{source_filename}' contains {len(reader.pages)} page(s) but no extractable text.",
            recovery_instructions=(
                "The PDF appears to be a scanned image. Ask the user for a text-selectable PDF "
                "or paste their resume details directly in chat."
            ),
        ).model_dump()

    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
    sections = _split_sections(lines)

    email_match = _EMAIL_RE.search(full_text)
    phone_match = _PHONE_RE.search(full_text)
    linkedin_match = _LINKEDIN_RE.search(full_text)
    github_match = _GITHUB_RE.search(full_text)

    full_name = "Candidate Name"
    for candidate_line in sections["header"][:4]:
        if (
            not _EMAIL_RE.search(candidate_line)
            and not _PHONE_RE.search(candidate_line)
            and "linkedin.com" not in candidate_line.lower()
            and "github.com" not in candidate_line.lower()
            and len(candidate_line.split()) <= 5
        ):
            full_name = candidate_line
            break

    profile = ResumeProfile(
        full_name=full_name,
        phone=phone_match.group(0) if phone_match else "",
        email=email_match.group(0) if email_match else "",
        linkedin=linkedin_match.group(0) if linkedin_match else "",
        github=github_match.group(0) if github_match else "",
        education=_parse_education(sections["education"]),
        experience=_parse_experience(sections["experience"]),
        projects=_parse_projects(sections["projects"]),
        skills=_parse_skills(sections["skills"], full_text),
    )

    gaps = _identify_gaps(profile, full_text, revision_goals)
    parsed = ParsedResumeOutput(
        source_filename=source_filename,
        page_count=len(reader.pages),
        raw_text_preview=full_text[:1500],
        extracted_profile=profile,
        identified_gaps=gaps,
    )
    return ToolResponse(status="success", data=parsed.model_dump()).model_dump()


def extract_resume_pdf_content(
    pdf_path: str = "",
    revision_goals: str = "",
    pdf_base64: str = "",
    filename: str = "uploaded_resume.pdf",
) -> dict[str, Any]:
    """Extracts text and structured resume sections from an uploaded PDF file or base64 payload.

    Supports either a safe local `pdf_path` (confined to temp, artifacts, or
    working directories) or a `pdf_base64` payload (capped at 5 MB and verified
    for the `%PDF-` signature). Reads every page via `pypdf.PdfReader`,
    heuristically maps contact metadata and sections into a `ResumeProfile`, and
    flags ATS or quantification gaps in `ParsedResumeOutput`.

    Args:
        pdf_path: Filesystem path to the uploaded PDF resume.
        revision_goals: Optional user notes describing target roles or desired revisions.
        pdf_base64: Optional base64-encoded PDF file contents.
        filename: Logical filename when `pdf_base64` is supplied.

    Returns:
        Serialized `ToolResponse` dictionary containing `ParsedResumeOutput` in
        `data` on success, or guided `recovery_instructions` if the file is
        missing, disallowed, lacks a `%PDF-` header, is encrypted, or cannot be parsed.
    """
    if pdf_base64 and pdf_base64.strip():
        pdf_bytes, b64_err = _decode_pdf_base64(pdf_base64)
        if b64_err is not None or pdf_bytes is None:
            return b64_err  # type: ignore[return-value]

        safe_filename = Path(filename or "uploaded_resume.pdf").name or "uploaded_resume.pdf"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                tmp_file.write(pdf_bytes)
                tmp_path = Path(tmp_file.name)
            return _parse_pdf_file(
                tmp_path,
                source_filename=safe_filename,
                revision_goals=revision_goals,
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    if not pdf_path or not pdf_path.strip():
        return ToolResponse(
            status="error",
            error_code="MISSING_PDF_PATH",
            error_message="No PDF file path or base64 payload was provided.",
            recovery_instructions=(
                "Ask the user to upload a PDF resume via the upload endpoint, pass `pdf_base64`, "
                "or provide a valid path to a .pdf file."
            ),
        ).model_dump()

    validated_path, path_err = _validate_pdf_path(pdf_path)
    if path_err is not None or validated_path is None:
        return path_err  # type: ignore[return-value]

    return _parse_pdf_file(
        validated_path,
        source_filename=validated_path.name,
        revision_goals=revision_goals,
    )
