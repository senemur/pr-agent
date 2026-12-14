"""Unit tests for FastAPI dashboard, GitHub HMAC webhook, and HITL approval flow."""

import hashlib
import hmac
import json
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from pr_agent.api import AgentJob, JobManager, create_app, verify_github_signature
from pr_agent.config import Settings


def _sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


class _DummyGitHubContext:
    def __init__(self, mock_client: AsyncMock) -> None:
        self._client = mock_client

    async def __aenter__(self) -> AsyncMock:
        return self._client

    async def __aexit__(self, *args: object) -> None:
        return None


def test_dashboard_and_health_endpoints(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, TRACE_DIR=tmp_path / "traces")
    app = create_app(settings, eval_results_dir=tmp_path / "evals")
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "PR Agent — AI-Native Control Plane" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert "docker_sandbox_ready" in data


def test_webhook_hmac_verification_and_comment_trigger(tmp_path: Path, monkeypatch) -> None:
    secret = "super-secret-key"
    settings = Settings(
        _env_file=None,
        GITHUB_WEBHOOK_SECRET=secret,
        TRACE_DIR=tmp_path / "traces",
    )
    manager = JobManager(settings)
    queued_urls: list[str] = []

    def _fake_start(pr_url: str, *, use_fallback: bool = False) -> AgentJob:
        queued_urls.append(pr_url)
        job = AgentJob(id="job12345", kind="review", status="queued", title=f"PR Review: {pr_url}")
        manager._jobs[job.id] = job
        return job

    monkeypatch.setattr(manager, "start_review_job", _fake_start)
    app = create_app(settings, job_manager=manager, eval_results_dir=tmp_path / "evals")
    client = TestClient(app)

    payload = {
        "action": "created",
        "issue": {
            "html_url": "https://github.com/senemur/pr-agent/pull/7",
            "pull_request": {"url": "https://api.github.com/repos/senemur/pr-agent/pulls/7"},
        },
        "comment": {"body": "Hey @pr-agent review this please!"},
    }
    raw = json.dumps(payload).encode("utf-8")

    # 1. Invalid signature must be rejected with 401
    bad = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "X-GitHub-Event": "issue_comment",
            "X-Hub-Signature-256": "sha256=deadbeef",
        },
    )
    assert bad.status_code == 401
    assert queued_urls == []

    # 2. Valid HMAC signature triggers PR review job
    good = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "X-GitHub-Event": "issue_comment",
            "X-Hub-Signature-256": _sign(secret, raw),
        },
    )
    assert good.status_code == 200
    body = good.json()
    assert body["accepted"] is True
    assert body["job_id"] == "job12345"
    assert queued_urls == ["https://github.com/senemur/pr-agent/pull/7"]

    # 3. Unrelated comment without @pr-agent review is cleanly ignored
    ignored_raw = json.dumps(
        {
            "action": "created",
            "issue": {"html_url": "https://github.com/senemur/pr-agent/issues/9"},
            "comment": {"body": "Looks good!"},
        }
    ).encode("utf-8")
    ignored = client.post(
        "/webhooks/github",
        content=ignored_raw,
        headers={
            "X-GitHub-Event": "issue_comment",
            "X-Hub-Signature-256": _sign(secret, ignored_raw),
        },
    )
    assert ignored.status_code == 200
    assert ignored.json()["accepted"] is False


def test_hitl_approve_and_reject_flow(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, GITHUB_TOKEN="fake-token", TRACE_DIR=tmp_path / "traces")
    mock_gh = AsyncMock()
    mock_gh.post_pull_request_review.return_value = (
        "https://github.com/senemur/pr-agent/pull/3#pullrequestreview-99"
    )
    manager = JobManager(settings, github_client_factory=lambda: _DummyGitHubContext(mock_gh))

    review_job = AgentJob(
        id="rev_ok",
        kind="review",
        status="awaiting_approval",
        title="PR Review: senemur/pr-agent#3",
        review_data={
            "pr_ref": {"owner": "senemur", "repo": "pr-agent", "number": 3},
            "head_sha": "abc123",
            "summary_markdown": "## Summary",
            "inline_comments": [
                {"path": "app.py", "line": 10, "body": "Fix bug", "side": "RIGHT"}
            ],
            "posted_review_url": None,
        },
    )
    reject_job = AgentJob(
        id="rev_no",
        kind="review",
        status="awaiting_approval",
        title="PR Review: senemur/pr-agent#4",
        review_data={"pr_ref": {"owner": "senemur", "repo": "pr-agent", "number": 4}},
    )
    manager._jobs[review_job.id] = review_job
    manager._jobs[reject_job.id] = reject_job

    app = create_app(settings, job_manager=manager, eval_results_dir=tmp_path / "evals")
    client = TestClient(app)

    # Approve posts to GitHub and transitions to 'approved'
    approved = client.post("/api/jobs/rev_ok/approve")
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert (
        approved.json()["review_data"]["posted_review_url"]
        == "https://github.com/senemur/pr-agent/pull/3#pullrequestreview-99"
    )
    mock_gh.post_pull_request_review.assert_awaited_once()

    # Reject discards cleanly without calling GitHub
    rejected = client.post("/api/jobs/rev_no/reject", json={"reason": "Noisy"})
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert mock_gh.post_pull_request_review.await_count == 1


def test_verify_github_signature_edge_cases() -> None:
    assert verify_github_signature(b"hello", None, "secret") is False
    assert verify_github_signature(b"hello", "sha1=abc", "secret") is False
    assert verify_github_signature(b"hello", _sign("secret", b"hello"), "secret") is True
