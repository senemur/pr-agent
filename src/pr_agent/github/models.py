"""Data models for GitHub Pull Requests, files, and review payloads."""

import re

from pydantic import BaseModel, Field

_PR_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<number>\d+)(?:/.*)?$"
)
_PR_SHORT_RE = re.compile(r"^(?P<owner>[^/\s#]+)/(?P<repo>[^/\s#]+)#(?P<number>\d+)$")


class PRReference(BaseModel):
    """Uniquely identifies a GitHub Pull Request."""

    owner: str
    repo: str
    number: int

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}#{self.number}"


def parse_pr_url(raw: str) -> PRReference:
    """Parse either 'https://github.com/owner/repo/pull/123' or 'owner/repo#123'."""
    cleaned = raw.strip()
    match = _PR_URL_RE.match(cleaned) or _PR_SHORT_RE.match(cleaned)
    if not match:
        raise ValueError(
            f"Invalid PR reference '{raw}'. Expected 'https://github.com/owner/repo/pull/123' "
            "or 'owner/repo#123'."
        )
    return PRReference(
        owner=match.group("owner"),
        repo=match.group("repo"),
        number=int(match.group("number")),
    )


class PRFile(BaseModel):
    """A single file changed in a Pull Request."""

    filename: str
    status: str  # added, modified, removed, renamed, ...
    additions: int = 0
    deletions: int = 0
    patch: str | None = None
    previous_filename: str | None = None


class PullRequest(BaseModel):
    """Normalized Pull Request metadata along with its changed files."""

    ref: PRReference
    title: str
    body: str = ""
    author: str = "unknown"
    base_branch: str
    head_branch: str
    head_sha: str
    html_url: str
    files: list[PRFile] = Field(default_factory=list)


class ReviewCommentPayload(BaseModel):
    """Inline comment payload accepted by GitHub's Pull Request Review API."""

    path: str
    line: int
    body: str
    side: str = "RIGHT"
