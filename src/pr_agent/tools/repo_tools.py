"""Repository navigation, editing, git inspection, and test-running tools."""

import asyncio
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from pr_agent.sandbox import SandboxRunner
from pr_agent.tools.registry import ToolRegistry

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "dist",
        "build",
    }
)


def resolve_safe_path(repo_root: Path, rel_path: str, *, allow_git_dir: bool = False) -> Path:
    """Resolve rel_path strictly inside repo_root, rejecting traversal escapes."""
    root = repo_root.resolve()
    candidate = (root / rel_path).resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path '{rel_path}' escapes repository root.") from exc

    if not allow_git_dir and ".git" in relative.parts:
        raise ValueError("Access to '.git' internals is not allowed.")

    return candidate


class ListFilesArgs(BaseModel):
    path: str = Field(default=".", description="Relative directory path inside the repository.")
    max_depth: int = Field(default=3, ge=1, le=6, description="Maximum directory depth to list.")


class SearchCodeArgs(BaseModel):
    query: str = Field(description="Text or regex pattern to search for.")
    path: str = Field(default=".", description="Relative directory or file to search inside.")
    case_sensitive: bool = Field(default=False, description="Whether search is case-sensitive.")


class ReadFileArgs(BaseModel):
    path: str = Field(description="Relative file path to read.")
    start_line: int = Field(default=1, ge=1, description="1-based starting line number.")
    end_line: int = Field(default=200, ge=1, description="1-based inclusive ending line number.")


class EditFileArgs(BaseModel):
    path: str = Field(description="Relative file path to modify.")
    old_text: str = Field(
        description="Exact existing text block to replace (must match uniquely in the file)."
    )
    new_text: str = Field(description="Replacement text block.")


class WriteFileArgs(BaseModel):
    path: str = Field(description="Relative file path to create or overwrite.")
    content: str = Field(description="Full file contents to write.")


class RunTestsArgs(BaseModel):
    command: str | None = Field(
        default=None,
        description="Test command to run (omit to run the repository's default test command).",
    )


class GitDiffArgs(BaseModel):
    pass


class FinishArgs(BaseModel):
    summary: str = Field(description="Clear summary of the root cause and the fix applied.")
    tests_passed: bool = Field(
        description="True only if you ran the tests after your final edit and they passed."
    )


def build_repo_tool_registry(
    repo_root: Path,
    sandbox: SandboxRunner,
    *,
    default_test_command: str = "pytest",
) -> ToolRegistry:
    """Create a ToolRegistry wired to a specific repository and sandbox runner."""
    root = repo_root.resolve()
    registry = ToolRegistry()

    async def _list_files(args: ListFilesArgs) -> str:
        target = resolve_safe_path(root, args.path)
        if not target.exists():
            return f"ERROR: Directory '{args.path}' does not exist."
        if not target.is_dir():
            return f"ERROR: '{args.path}' is not a directory."

        entries: list[str] = []
        base_depth = len(target.parts)
        for dirpath, dirnames, filenames in os.walk(target):
            current = Path(dirpath)
            depth = len(current.parts) - base_depth
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)

            if depth >= args.max_depth:
                dirnames.clear()

            rel_dir = current.relative_to(root)
            prefix = "" if str(rel_dir) == "." else f"{rel_dir.as_posix()}/"
            for name in sorted(filenames):
                entries.append(f"{prefix}{name}")
                if len(entries) >= 200:
                    entries.append("... [listing truncated at 200 files]")
                    return "\n".join(entries)

        return "\n".join(entries) if entries else "(empty directory)"

    async def _search_code(args: SearchCodeArgs) -> str:
        target = resolve_safe_path(root, args.path)
        if not target.exists():
            return f"ERROR: Path '{args.path}' does not exist."

        flags = 0 if args.case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(args.query, flags)
        except re.error:
            pattern = re.compile(re.escape(args.query), flags)

        matches: list[str] = []
        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
                for name in sorted(filenames):
                    files_to_scan.append(Path(dirpath) / name)

        for file_path in files_to_scan:
            if file_path.stat().st_size > 512_000:
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            rel = file_path.relative_to(root).as_posix()
            for line_no, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(f"{rel}:{line_no}: {line.strip()}")
                    if len(matches) >= 50:
                        matches.append("... [search truncated at 50 matches]")
                        return "\n".join(matches)

        return "\n".join(matches) if matches else f"No matches found for '{args.query}'."

    async def _read_file(args: ReadFileArgs) -> str:
        target = resolve_safe_path(root, args.path)
        if not target.exists() or not target.is_file():
            return f"ERROR: File '{args.path}' does not exist."

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = min(args.start_line, max(total, 1))
        end = min(args.end_line, total)
        if start > end and total > 0:
            return f"ERROR: start_line ({args.start_line}) > end_line ({args.end_line})."

        numbered = [f"{i:>5} | {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"File: {args.path} (showing lines {start}-{end} of {total})"
        return header + "\n" + "\n".join(numbered)

    async def _edit_file(args: EditFileArgs) -> str:
        target = resolve_safe_path(root, args.path)
        if not target.exists() or not target.is_file():
            return f"ERROR: File '{args.path}' does not exist. Use write_file to create it."

        content = target.read_text(encoding="utf-8")
        count = content.count(args.old_text)
        if count == 0:
            return (
                f"ERROR: old_text not found in '{args.path}'. "
                "Read the file again and provide exact matching lines."
            )
        if count > 1:
            return (
                f"ERROR: old_text matched {count} times in '{args.path}'. "
                "Include more surrounding context so it matches uniquely."
            )

        updated = content.replace(args.old_text, args.new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return f"OK: Updated '{args.path}'."

    async def _write_file(args: WriteFileArgs) -> str:
        target = resolve_safe_path(root, args.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        return f"OK: Wrote {len(args.content)} chars to '{args.path}'."

    async def _run_tests(args: RunTestsArgs) -> str:
        cmd = (args.command or default_test_command).strip()
        result = await sandbox.run(cmd, timeout_seconds=60)
        return result.format_for_llm()

    async def _git_diff(_args: GitDiffArgs) -> str:
        proc = await asyncio.create_subprocess_exec(
            "git",
            "diff",
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        diff_text = stdout_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()
            return f"ERROR: git diff failed: {err}"
        return diff_text if diff_text else "(no unstaged changes in tracked files)"

    async def _finish(args: FinishArgs) -> str:
        return f"FINISHED (tests_passed={args.tests_passed}): {args.summary}"

    registry.register(
        name="list_files",
        description="List files in the repository to understand project layout.",
        args_model=ListFilesArgs,
        handler=_list_files,
    )
    registry.register(
        name="search_code",
        description="Search for text or regex patterns across repository source files.",
        args_model=SearchCodeArgs,
        handler=_search_code,
    )
    registry.register(
        name="read_file",
        description="Read a line-numbered slice of a source file.",
        args_model=ReadFileArgs,
        handler=_read_file,
    )
    registry.register(
        name="edit_file",
        description="Replace an exact unique block of text in an existing file.",
        args_model=EditFileArgs,
        handler=_edit_file,
    )
    registry.register(
        name="write_file",
        description="Create a new file or overwrite an existing file completely.",
        args_model=WriteFileArgs,
        handler=_write_file,
    )
    registry.register(
        name="run_tests",
        description="Run the test suite inside the isolated sandbox and inspect output.",
        args_model=RunTestsArgs,
        handler=_run_tests,
    )
    registry.register(
        name="git_diff",
        description="Inspect current git diff of your edits before finishing.",
        args_model=GitDiffArgs,
        handler=_git_diff,
    )
    registry.register(
        name="finish",
        description="Call this once you have verified your fix with tests and are ready to finish.",
        args_model=FinishArgs,
        handler=_finish,
    )

    return registry
