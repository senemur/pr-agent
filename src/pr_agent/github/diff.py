"""Diff parsing, line-number annotation, and context-budget filtering."""

import re
from pathlib import PurePosixPath

from pydantic import BaseModel, Field

from pr_agent.github.models import PRFile, PullRequest

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

# Files that add huge token noise without meaningful code-review signal.
IGNORED_FILENAMES: frozenset[str] = frozenset(
    {
        "uv.lock",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
    }
)

IGNORED_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.css",
    ".map",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".svg",
    ".pdf",
    ".woff",
    ".woff2",
    ".ttf",
    ".pyc",
    ".whl",
    ".zip",
)


class AnnotatedFileDiff(BaseModel):
    """A file's diff annotated with exact RIGHT-side line numbers."""

    filename: str
    status: str
    annotated_patch: str
    valid_comment_lines: set[int] = Field(default_factory=set)
    truncated: bool = False


class PreparedPRContext(BaseModel):
    """Token-budgeted PR context ready to feed into the reviewer LLM."""

    rendered_diff: str
    included_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    valid_lines_by_file: dict[str, set[int]] = Field(default_factory=dict)


def should_skip_file(pr_file: PRFile) -> str | None:
    """Return a skip reason if the file should be excluded from LLM review."""
    lower_path = pr_file.filename.lower()
    basename = PurePosixPath(lower_path).name

    if basename in IGNORED_FILENAMES:
        return "lockfile"
    if lower_path.endswith(IGNORED_SUFFIXES):
        return "binary/generated asset"
    if not pr_file.patch:
        return "no text patch (binary or too large)"
    return None


def annotate_patch_with_line_numbers(
    patch: str, *, max_lines: int = 400
) -> tuple[str, set[int], bool]:
    """Annotate unified diff lines with exact new-file (RIGHT side) line numbers.

    Why: LLMs frequently miscount line numbers in raw unified diffs. Prefixing
    every context/added line with its exact line number dramatically improves
    inline review accuracy and gives us a deterministic validation set.
    """
    output_lines: list[str] = []
    valid_lines: set[int] = set()
    current_new_line: int | None = None
    truncated = False

    raw_lines = patch.splitlines()
    for idx, line in enumerate(raw_lines):
        if idx >= max_lines:
            truncated = True
            output_lines.append(
                f"... [diff truncated after {max_lines} lines; "
                f"{len(raw_lines) - idx} lines omitted]"
            )
            break

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match:
            current_new_line = int(hunk_match.group(1))
            output_lines.append(line)
            continue

        if current_new_line is None:
            output_lines.append(line)
            continue

        if line.startswith("+"):
            output_lines.append(f"{current_new_line:>5} | {line}")
            valid_lines.add(current_new_line)
            current_new_line += 1
        elif line.startswith("-"):
            output_lines.append(f"      | {line}")
        elif line.startswith("\\"):
            output_lines.append(f"      | {line}")
        else:
            # Context line (present in both old and new file)
            output_lines.append(f"{current_new_line:>5} | {line}")
            valid_lines.add(current_new_line)
            current_new_line += 1

    return "\n".join(output_lines), valid_lines, truncated


def prepare_pr_context(
    pr: PullRequest,
    *,
    max_total_chars: int = 36_000,
    max_lines_per_file: int = 400,
) -> PreparedPRContext:
    """Filter, annotate, and budget a Pull Request's diffs for LLM consumption."""
    sections: list[str] = []
    included_files: list[str] = []
    skipped_files: list[str] = []
    valid_lines_by_file: dict[str, set[int]] = {}
    used_chars = 0

    for pr_file in pr.files:
        skip_reason = should_skip_file(pr_file)
        if skip_reason is not None:
            skipped_files.append(f"{pr_file.filename} ({skip_reason})")
            continue

        annotated, valid_lines, _ = annotate_patch_with_line_numbers(
            pr_file.patch or "",
            max_lines=max_lines_per_file,
        )
        section = (
            f"### File: {pr_file.filename} "
            f"[{pr_file.status} +{pr_file.additions}/-{pr_file.deletions}]\n"
            f"```diff\n{annotated}\n```"
        )

        if used_chars + len(section) > max_total_chars and included_files:
            skipped_files.append(f"{pr_file.filename} (context budget exceeded)")
            continue

        sections.append(section)
        included_files.append(pr_file.filename)
        valid_lines_by_file[pr_file.filename] = valid_lines
        used_chars += len(section)

    rendered = "\n\n".join(sections) if sections else "(No reviewable text diffs found.)"
    return PreparedPRContext(
        rendered_diff=rendered,
        included_files=included_files,
        skipped_files=skipped_files,
        valid_lines_by_file=valid_lines_by_file,
    )
