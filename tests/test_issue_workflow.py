"""End-to-end tests for Git ops, IssueToPRWorkflow, @pr-agent fix webhook, and HITL Draft PR."""

import hashlib
import hmac
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from pydantic import BaseModel

from pr_agent.agent import IssueToPRWorkflow
from pr_agent.api import AgentJob, JobManager, create_app
from pr_agent.config import Settings
from pr_agent.github import GitHubIssue, IssueReference, make_issue_branch_name
from pr_agent.llm import (
    LLMProvider,
    LLMResponse,
    LLMRouter,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


def _run_git_sync(args: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_bare_origin_repo(tmp_path: Path) -> Path:
    """Create a real local bare Git repository with an initial buggy commit on main."""
    bare_dir = tmp_path / "origin.git"
    seed_dir = tmp_path / "seed"
    bare_dir.mkdir()
    seed_dir.mkdir()

    _run_git_sync(["init", "--bare", "-b", "main"], cwd=bare_dir)
    _run_git_sync(["init", "-b", "main"], cwd=seed_dir)
    (seed_dir / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (seed_dir / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    _run_git_sync(["add", "."], cwd=seed_dir)
    _run_git_sync(
        ["-c", "user.name=seed", "-c", "user.email=seed@local", "commit", "-m", "initial"],
        cwd=seed_dir,
    )
    _run_git_sync(["remote", "add", "origin", str(bare_dir)], cwd=seed_dir)
    _run_git_sync(["push", "-u", "origin", "main"], cwd=seed_dir)
    return bare_dir


class _ScriptedFixProvider(LLMProvider):
    provider_name = "scripted"
    model = "mock-fix"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)


def _tc(name: str, args: dict) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCall(id=f"c_{name}", name=name, arguments=args)],
        usage=TokenUsage(
            input_tokens=30,
            output_tokens=15,
            total_tokens=45,
            estimated_cost_usd=0.0,
        ),
        model="mock-fix",
        provider="scripted",
        latency_ms=5.0,
    )


class _DummyGHContext:
    def __init__(self, mock_gh: AsyncMock) -> None:
        self._gh = mock_gh

    async def __aenter__(self) -> AsyncMock:
        return self._gh

    async def __aexit__(self, *args: object) -> None:
        return None


def test_make_issue_branch_name() -> None:
    assert (
        make_issue_branch_name(42, "Fix off-by-one bug in pagination!")
        == "fix/issue-42-fix-off-by-one-bug-in-pagination"
    )
    long_branch = make_issue_branch_name(7, "A" * 100)
    assert len(long_branch) <= 58
    assert long_branch.startswith("fix/issue-7-")


async def test_issue_to_pr_workflow_clone_solve_push_and_draft_pr(tmp_path: Path) -> None:
    bare_origin = _create_bare_origin_repo(tmp_path)

    issue = GitHubIssue(
        ref=IssueReference(owner="senemur", repo="demo", number=42),
        title="add() subtracts instead of adding",
        body="Please fix calc.py so add(2, 3) returns 5.",
        html_url="https://github.com/senemur/demo/issues/42",
    )
    mock_gh = AsyncMock()
    mock_gh.get_issue.return_value = issue
    mock_gh.create_pull_request.return_value = "https://github.com/senemur/demo/pull/43"

    provider = _ScriptedFixProvider(
        [
            _tc(
                "edit_file",
                {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"},
            ),
            _tc("run_tests", {"command": f"{sys.executable} -m pytest -q"}),
            _tc("finish", {"summary": "Fixed add() operator.", "tests_passed": True}),
        ]
    )
    router = LLMRouter(primary=provider, max_retries=0)
    workflow = IssueToPRWorkflow(llm=router, github=mock_gh)

    # Phase 1: Prepare fix (must NOT push or open PR yet!)
    prepared = await workflow.prepare_fix(
        "senemur/demo#42",
        workspace_root=tmp_path / "runs",
        sandbox_mode="local",
        max_steps=5,
        clone_url_override=str(bare_origin),
    )

    assert prepared.base_branch == "main"
    assert prepared.branch_name.startswith("fix/issue-42-")
    assert prepared.solve_result.status == "solved"
    assert prepared.changed_files == ["calc.py"]
    assert prepared.draft_pr_url is None
    mock_gh.create_pull_request.assert_not_awaited()

    # Phase 2: Human approves -> commit, push branch to real bare remote, open Draft PR!
    published = await workflow.publish_draft_pr(prepared, draft=True)

    assert published.commit_sha is not None
    assert published.draft_pr_url == "https://github.com/senemur/demo/pull/43"
    mock_gh.create_pull_request.assert_awaited_once()
    call_kwargs = mock_gh.create_pull_request.call_args.kwargs
    assert call_kwargs["draft"] is True
    assert call_kwargs["base"] == "main"
    assert call_kwargs["head"] == prepared.branch_name
    assert "Closes #42" in call_kwargs["body"]

    # Verify the branch actually landed on the bare remote repository
    remote_branches = _run_git_sync(["branch"], cwd=bare_origin)
    assert prepared.branch_name in remote_branches


def test_webhook_fix_trigger_and_dashboard_hitl_draft_pr(tmp_path: Path, monkeypatch) -> None:
    bare_origin = _create_bare_origin_repo(tmp_path)
    secret = "webhook-secret"
    settings = Settings(
        _env_file=None,
        GEMINI_API_KEY="dummy",
        GITHUB_TOKEN="dummy",
        GITHUB_WEBHOOK_SECRET=secret,
        TRACE_DIR=tmp_path / "traces",
    )

    # Clone a working copy with an uncommitted fix ready for HITL approval
    work_dir = tmp_path / "work"
    _run_git_sync(["clone", str(bare_origin), str(work_dir)])
    _run_git_sync(["checkout", "-b", "fix/issue-9-add-bug"], cwd=work_dir)
    (work_dir / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    mock_gh = AsyncMock()
    mock_gh.create_pull_request.return_value = "https://github.com/senemur/demo/pull/10"
    manager = JobManager(settings, github_client_factory=lambda: _DummyGHContext(mock_gh))

    queued_issues: list[str] = []

    def _fake_start_fix(issue_url: str, **_kwargs) -> AgentJob:
        queued_issues.append(issue_url)
        job = AgentJob(id="fix999", kind="solve", status="queued", title=f"Issue Fix: {issue_url}")
        manager._jobs[job.id] = job
        return job

    monkeypatch.setattr(manager, "start_issue_fix_job", _fake_start_fix)
    # Use no token in git push against local bare repo
    settings.github_token = None

    app = create_app(settings, job_manager=manager, eval_results_dir=tmp_path / "evals")
    client = TestClient(app)

    # 1. @pr-agent fix on a regular Issue triggers issue-fix workflow
    payload = {
        "action": "created",
        "issue": {"html_url": "https://github.com/senemur/demo/issues/9"},
        "comment": {"body": "@pr-agent fix please"},
    }
    raw = json.dumps(payload).encode("utf-8")
    sig = "sha256=" + hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()

    resp = client.post(
        "/webhooks/github",
        content=raw,
        headers={"X-GitHub-Event": "issue_comment", "X-Hub-Signature-256": sig},
    )
    assert resp.status_code == 200
    assert resp.json()["accepted"] is True
    assert resp.json()["action"] == "fix"
    assert queued_issues == ["https://github.com/senemur/demo/issues/9"]

    # 2. HITL Approve on an awaiting_approval fix job pushes branch and opens Draft PR
    fix_job = AgentJob(
        id="hitl_fix",
        kind="solve",
        status="awaiting_approval",
        title="Issue Fix: senemur/demo#9",
        fix_data={
            "issue": {
                "ref": {"owner": "senemur", "repo": "demo", "number": 9},
                "title": "Fix add bug",
                "body": "",
                "author": "senemur",
                "state": "open",
                "labels": [],
                "html_url": "https://github.com/senemur/demo/issues/9",
            },
            "workspace_dir": str(work_dir),
            "base_branch": "main",
            "branch_name": "fix/issue-9-add-bug",
            "solve_result": {
                "status": "solved",
                "summary": "Fixed add()",
                "tests_passed": True,
                "git_diff": "",
                "sandbox_mode": "local",
                "steps": [],
                "total_tokens": 100,
                "total_cost_usd": 0.0,
            },
            "changed_files": ["calc.py"],
            "pr_title": "Fix #9: Fix add bug",
            "pr_body": "Closes #9",
        },
    )
    manager._jobs[fix_job.id] = fix_job

    approve_resp = client.post("/api/jobs/hitl_fix/approve")
    assert approve_resp.status_code == 200
    approved_body = approve_resp.json()
    assert approved_body["status"] == "approved"
    assert approved_body["fix_data"]["draft_pr_url"] == "https://github.com/senemur/demo/pull/10"
    assert approved_body["fix_data"]["commit_sha"]
    assert "fix/issue-9-add-bug" in _run_git_sync(["branch"], cwd=bare_origin)
