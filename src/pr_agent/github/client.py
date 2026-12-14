"""Async GitHub REST API client for reading Pull Requests and posting reviews."""

import base64
from typing import Any

import httpx

from pr_agent.github.models import (
    GitHubIssue,
    IssueReference,
    PRFile,
    PRReference,
    PullRequest,
    ReviewCommentPayload,
)


class GitHubAPIError(Exception):
    """Raised when a GitHub REST API request fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GitHubClient:
    """Lightweight async GitHub REST v3 client."""

    BASE_URL = "https://api.github.com"

    def __init__(self, token: str | None = None, *, timeout: float = 30.0) -> None:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "pr-agent/0.1.0",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        self._has_token = bool(token)
        self._client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers=headers,
            timeout=timeout,
        )

    async def __aenter__(self) -> "GitHubClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def _raise_for_status(self, response: httpx.Response, context: str) -> None:
        if response.is_success:
            return
        try:
            detail = response.json().get("message", response.text)
        except Exception:
            detail = response.text
        raise GitHubAPIError(
            f"GitHub API error ({response.status_code}) while {context}: {detail}",
            status_code=response.status_code,
        )

    async def get_pull_request(self, ref: PRReference) -> PullRequest:
        """Fetch PR metadata and all changed files (paginated)."""
        pr_resp = await self._client.get(
            f"/repos/{ref.owner}/{ref.repo}/pulls/{ref.number}"
        )
        self._raise_for_status(pr_resp, f"fetching PR {ref.full_name}")
        pr_data: dict[str, Any] = pr_resp.json()

        files: list[PRFile] = []
        page = 1
        while True:
            files_resp = await self._client.get(
                f"/repos/{ref.owner}/{ref.repo}/pulls/{ref.number}/files",
                params={"per_page": 100, "page": page},
            )
            self._raise_for_status(files_resp, f"fetching files for PR {ref.full_name}")
            batch: list[dict[str, Any]] = files_resp.json()
            if not batch:
                break

            for item in batch:
                files.append(
                    PRFile(
                        filename=item["filename"],
                        status=item["status"],
                        additions=item.get("additions", 0),
                        deletions=item.get("deletions", 0),
                        patch=item.get("patch"),
                        previous_filename=item.get("previous_filename"),
                    )
                )

            if len(batch) < 100:
                break
            page += 1

        return PullRequest(
            ref=ref,
            title=pr_data.get("title", ""),
            body=pr_data.get("body") or "",
            author=(pr_data.get("user") or {}).get("login", "unknown"),
            base_branch=(pr_data.get("base") or {}).get("ref", "main"),
            head_branch=(pr_data.get("head") or {}).get("ref", ""),
            head_sha=(pr_data.get("head") or {}).get("sha", ""),
            html_url=pr_data.get("html_url", ""),
            files=files,
        )

    async def get_file_content(
        self, ref: PRReference, path: str, *, commit_sha: str
    ) -> str | None:
        """Fetch raw text content of a file at a specific commit SHA."""
        resp = await self._client.get(
            f"/repos/{ref.owner}/{ref.repo}/contents/{path}",
            params={"ref": commit_sha},
        )
        if resp.status_code == 404:
            return None
        self._raise_for_status(resp, f"fetching content for {path}")
        data = resp.json()
        if data.get("encoding") == "base64" and data.get("content"):
            return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        return None

    async def post_pull_request_review(
        self,
        ref: PRReference,
        *,
        head_sha: str,
        body: str,
        comments: list[ReviewCommentPayload],
        event: str = "COMMENT",
    ) -> str:
        """Submit a Pull Request review with optional inline comments."""
        if not self._has_token:
            raise GitHubAPIError(
                "GITHUB_TOKEN is required to post Pull Request reviews.",
                status_code=401,
            )

        payload: dict[str, Any] = {
            "commit_id": head_sha,
            "body": body,
            "event": event,
        }
        if comments:
            payload["comments"] = [c.model_dump() for c in comments]

        resp = await self._client.post(
            f"/repos/{ref.owner}/{ref.repo}/pulls/{ref.number}/reviews",
            json=payload,
        )
        self._raise_for_status(resp, f"posting review to PR {ref.full_name}")
        return resp.json().get("html_url", "")

    async def get_issue(self, ref: IssueReference) -> GitHubIssue:
        """Fetch a GitHub Issue by reference."""
        resp = await self._client.get(
            f"/repos/{ref.owner}/{ref.repo}/issues/{ref.number}"
        )
        self._raise_for_status(resp, f"fetching issue {ref.full_name}")
        data: dict[str, Any] = resp.json()
        return GitHubIssue(
            ref=ref,
            title=data.get("title", ""),
            body=data.get("body") or "",
            author=(data.get("user") or {}).get("login", "unknown"),
            state=data.get("state", "open"),
            labels=[lbl.get("name", "") for lbl in data.get("labels", []) if isinstance(lbl, dict)],
            html_url=data.get("html_url", ""),
        )

    async def create_pull_request(
        self,
        owner: str,
        repo: str,
        *,
        title: str,
        body: str,
        head: str,
        base: str = "main",
        draft: bool = True,
    ) -> str:
        """Create a Pull Request (Draft by default for Human-in-the-Loop safety)."""
        if not self._has_token:
            raise GitHubAPIError(
                "GITHUB_TOKEN is required to create a Pull Request.",
                status_code=401,
            )
        resp = await self._client.post(
            f"/repos/{owner}/{repo}/pulls",
            json={
                "title": title,
                "body": body,
                "head": head,
                "base": base,
                "draft": draft,
            },
        )
        self._raise_for_status(resp, f"creating PR on {owner}/{repo}")
        return resp.json().get("html_url", "")
