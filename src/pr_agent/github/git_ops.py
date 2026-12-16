"""Safe async Git operations with ephemeral token auth (never persists tokens to disk)."""

import asyncio
import base64
import os
import re
from pathlib import Path

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_CACHE_PARTS: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)


def _is_runtime_cache_path(rel_path: str) -> bool:
    clean = rel_path.strip().rstrip("/")
    parts = Path(clean).parts
    return any(p in _CACHE_PARTS for p in parts) or clean.endswith(".pyc")


class GitOperationError(Exception):
    """Raised when a Git subprocess command exits with a non-zero status."""


def make_issue_branch_name(issue_number: int, title: str, *, max_len: int = 58) -> str:
    """Create a clean, deterministic branch name like 'fix/issue-42-discount-bounds'."""
    slug = _SLUG_RE.sub("-", title.lower()).strip("-")
    prefix = f"fix/issue-{issue_number}"
    if not slug:
        return prefix
    budget = max_len - len(prefix) - 1
    trimmed = slug[:budget].rstrip("-")
    return f"{prefix}-{trimmed}" if trimmed else prefix


def _auth_header_args(token: str | None) -> list[str]:
    if not token:
        return []
    encoded = base64.b64encode(f"x-access-token:{token}".encode("ascii")).decode("ascii")
    return ["-c", f"http.extraheader=AUTHORIZATION: basic {encoded}"]


async def _run_git(
    args: list[str],
    *,
    cwd: Path | None = None,
    token: str | None = None,
    strip: bool = True,
) -> str:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    full_cmd = ["git", *_auth_header_args(token), *args]
    proc = await asyncio.create_subprocess_exec(
        *full_cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace").strip()
    if strip:
        stdout = stdout.strip()
    if proc.returncode != 0:
        # Never leak auth header or token in error messages
        safe_cmd = "git " + " ".join(args)
        raise GitOperationError(f"Command `{safe_cmd}` failed: {stderr or stdout.strip()}")
    return stdout


async def clone_repo(
    clone_url: str,
    dest_dir: Path,
    *,
    token: str | None = None,
    depth: int = 1,
) -> Path:
    """Shallow-clone a repository into dest_dir without persisting credentials."""
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    args = ["clone"]
    if depth > 0:
        args.extend(["--depth", str(depth)])
    args.extend([clone_url, str(dest_dir)])
    await _run_git(args, token=token)
    return dest_dir.resolve()


async def get_current_branch(repo_dir: Path) -> str:
    """Return the active branch name of a cloned repository."""
    branch = await _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir)
    return branch or "main"


async def create_branch(repo_dir: Path, branch_name: str) -> None:
    """Create and check out a new working branch."""
    await _run_git(["checkout", "-b", branch_name], cwd=repo_dir)


async def list_changed_files(repo_dir: Path) -> list[str]:
    """Return modified, added, or untracked relative file paths (excluding cache artifacts)."""
    out = await _run_git(["status", "--porcelain"], cwd=repo_dir, strip=False)
    files: list[str] = []
    for line in out.splitlines():
        if len(line) >= 4:
            path = line[3:].strip().strip('"')
            if " -> " in path:
                path = path.split(" -> ", 1)[1].strip().strip('"')
            if not _is_runtime_cache_path(path):
                files.append(path)
    return files


async def has_changes(repo_dir: Path) -> bool:
    """Return True if the working tree has staged, unstaged, or untracked changes."""
    return len(await list_changed_files(repo_dir)) > 0


async def commit_and_push(
    repo_dir: Path,
    *,
    branch_name: str,
    commit_message: str,
    token: str | None = None,
    author_name: str = "pr-agent",
    author_email: str = "pr-agent@users.noreply.github.com",
) -> str:
    """Stage non-cache changes, commit on branch_name, push to origin, and return short SHA."""
    files = await list_changed_files(repo_dir)
    if not files:
        raise GitOperationError("No repository changes to commit.")

    await _run_git(["add", "--", *files], cwd=repo_dir)
    await _run_git(
        [
            "-c",
            f"user.name={author_name}",
            "-c",
            f"user.email={author_email}",
            "commit",
            "-m",
            commit_message,
        ],
        cwd=repo_dir,
    )
    sha = await _run_git(["rev-parse", "--short", "HEAD"], cwd=repo_dir)
    await _run_git(["push", "-u", "origin", branch_name], cwd=repo_dir, token=token)
    return sha
