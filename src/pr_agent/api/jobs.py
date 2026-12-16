"""Background agent job manager with SSE event streaming and HITL approval state."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from pr_agent.agent import (
    AgentStep,
    IssueSolverAgent,
    IssueToPRWorkflow,
    PreparedIssueFix,
    PRReviewer,
)
from pr_agent.agent.reviewer import format_github_summary_body
from pr_agent.config import Settings
from pr_agent.github import GitHubClient, PRReference, ReviewCommentPayload
from pr_agent.llm import create_llm_router
from pr_agent.sandbox import SandboxMode, create_sandbox
from pr_agent.tracing import save_trace

JobKind = Literal["review", "solve"]
JobStatus = Literal[
    "queued",
    "running",
    "awaiting_approval",
    "approved",
    "rejected",
    "completed",
    "failed",
]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class AgentJob(BaseModel):
    """Tracks lifecycle, live events, and HITL state of a single agent run."""

    id: str
    kind: JobKind
    status: JobStatus = "queued"
    title: str
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)
    provider: str | None = None
    model: str | None = None
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    events: list[dict[str, Any]] = Field(default_factory=list)
    review_data: dict[str, Any] | None = None
    solve_data: dict[str, Any] | None = None
    fix_data: dict[str, Any] | None = None
    error: str | None = None


class JobManager:
    """Manages async review/solve jobs, SSE subscribers, and HITL approval actions."""

    def __init__(
        self,
        settings: Settings,
        *,
        github_client_factory: Callable[[], GitHubClient] | None = None,
    ) -> None:
        self.settings = settings
        self._github_factory = github_client_factory or (
            lambda: GitHubClient(token=settings.github_token)
        )
        self._jobs: dict[str, AgentJob] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any] | None]]] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    def list_jobs(self) -> list[AgentJob]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> AgentJob | None:
        return self._jobs.get(job_id)

    def _emit(self, job: AgentJob, event_type: str, data: dict[str, Any]) -> None:
        job.updated_at = _utc_now()
        event = {"type": event_type, "timestamp": job.updated_at, "data": data}
        job.events.append(event)
        for queue in self._subscribers.get(job.id, []):
            queue.put_nowait(event)

    def _close_streams(self, job_id: str) -> None:
        for queue in self._subscribers.get(job_id, []):
            queue.put_nowait(None)

    async def subscribe(self, job_id: str) -> AsyncIterator[str]:
        """Yield SSE-formatted lines for past and future events of a job."""
        job = self._jobs.get(job_id)
        if job is None:
            return

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._subscribers.setdefault(job_id, []).append(queue)
        try:
            # Replay existing events first so late-connecting UI clients catch up cleanly
            for past_event in list(job.events):
                yield f"data: {json.dumps(past_event, ensure_ascii=False)}\n\n"

            if job.status in {"awaiting_approval", "approved", "rejected", "completed", "failed"}:
                return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            subs = self._subscribers.get(job_id, [])
            if queue in subs:
                subs.remove(queue)

    def start_review_job(self, pr_url: str, *, use_fallback: bool = False) -> AgentJob:
        """Queue an async PR review job that pauses for Human-in-the-Loop approval."""
        job = AgentJob(
            id=uuid.uuid4().hex[:8],
            kind="review",
            status="queued",
            title=f"PR Review: {pr_url}",
        )
        self._jobs[job.id] = job
        self._emit(job, "status", {"status": "queued", "message": f"Queued review for {pr_url}"})

        task = asyncio.create_task(self._run_review(job, pr_url, use_fallback=use_fallback))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _run_review(self, job: AgentJob, pr_url: str, *, use_fallback: bool) -> None:
        job.status = "running"
        self._emit(
            job,
            "status",
            {"status": "running", "message": "Fetching PR diff & reviewing..."},
        )
        try:
            router = create_llm_router(self.settings)
            async with self._github_factory() as gh:
                reviewer = PRReviewer(llm=router, github=gh)
                result = await reviewer.review_pr(
                    pr_url,
                    post_to_github=False,  # Always wait for HITL approval first!
                    use_fallback_only=use_fallback,
                )

            job.provider = result.llm_response.provider
            job.model = result.llm_response.model
            job.tokens = result.llm_response.usage.total_tokens
            job.cost_usd = result.llm_response.usage.estimated_cost_usd
            job.latency_ms = result.llm_response.latency_ms
            job.review_data = {
                "pr_ref": result.pr.ref.model_dump(),
                "pr_title": result.pr.title,
                "pr_author": result.pr.author,
                "pr_url": result.pr.html_url,
                "head_sha": result.pr.head_sha,
                "base_branch": result.pr.base_branch,
                "head_branch": result.pr.head_branch,
                "included_files": result.context.included_files,
                "skipped_files": result.context.skipped_files,
                "report": result.report.model_dump(),
                "inline_comments": [c.model_dump() for c in result.inline_comments],
                "general_findings": [f.model_dump() for f in result.general_findings],
                "summary_markdown": format_github_summary_body(
                    result.report, result.general_findings, result.context
                ),
                "posted_review_url": None,
            }

            save_trace(
                self.settings.trace_dir,
                "dashboard_pr_review",
                {
                    "job_id": job.id,
                    "pr": result.pr.ref.full_name,
                    "provider": job.provider,
                    "model": job.model,
                    "tokens": job.tokens,
                    "cost_usd": job.cost_usd,
                    "risk_level": result.report.risk_level,
                    "findings_count": len(result.report.findings),
                },
            )

            job.status = "awaiting_approval"
            self._emit(
                job,
                "done",
                {
                    "status": "awaiting_approval",
                    "findings_count": len(result.report.findings),
                    "risk_level": result.report.risk_level,
                },
            )
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            self._emit(job, "error", {"status": "failed", "error": str(exc)})
        finally:
            self._close_streams(job.id)

    async def approve_job(self, job_id: str) -> AgentJob:
        """Human-in-the-Loop approval for either a PR Review or a GitHub Issue Draft PR."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")
        if job.status != "awaiting_approval":
            raise ValueError(f"Job '{job_id}' is not awaiting approval.")

        if job.kind == "review" and job.review_data:
            return await self.approve_review_job(job_id)

        if job.kind == "solve" and job.fix_data:
            return await self.approve_issue_fix_job(job_id)

        raise ValueError(f"Job '{job_id}' has no approvable payload.")

    async def approve_review_job(self, job_id: str) -> AgentJob:
        """Human-in-the-Loop approval: publish grounded review comments to GitHub."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")
        if job.kind != "review" or job.status != "awaiting_approval" or not job.review_data:
            raise ValueError(f"Job '{job_id}' is not awaiting review approval.")

        ref = PRReference.model_validate(job.review_data["pr_ref"])
        comments = [
            ReviewCommentPayload.model_validate(c)
            for c in job.review_data["inline_comments"]
        ]
        async with self._github_factory() as gh:
            posted_url = await gh.post_pull_request_review(
                ref,
                head_sha=job.review_data["head_sha"],
                body=job.review_data["summary_markdown"],
                comments=comments,
                event="COMMENT",
            )

        job.review_data["posted_review_url"] = posted_url
        job.status = "approved"
        self._emit(job, "approved", {"status": "approved", "posted_review_url": posted_url})
        return job

    async def approve_issue_fix_job(self, job_id: str) -> AgentJob:
        """Human-in-the-Loop approval: commit, push branch, and open Draft PR on GitHub."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")
        if job.kind != "solve" or job.status != "awaiting_approval" or not job.fix_data:
            raise ValueError(f"Job '{job_id}' is not awaiting Draft PR approval.")

        prepared = PreparedIssueFix.model_validate(job.fix_data)
        router = create_llm_router(self.settings)
        async with self._github_factory() as gh:
            workflow = IssueToPRWorkflow(llm=router, github=gh)
            published = await workflow.publish_draft_pr(
                prepared,
                github_token=self.settings.github_token,
                draft=True,
            )

        job.fix_data = published.model_dump()
        job.status = "approved"
        self._emit(
            job,
            "approved",
            {
                "status": "approved",
                "draft_pr_url": published.draft_pr_url,
                "commit_sha": published.commit_sha,
            },
        )
        return job

    def start_issue_fix_job(
        self,
        issue_url: str,
        *,
        sandbox_mode: SandboxMode = "auto",
        test_cmd: str = "pytest",
        max_steps: int | None = None,
        use_fallback: bool = False,
    ) -> AgentJob:
        """Queue end-to-end GitHub Issue -> Clone -> Branch -> Solve -> HITL Draft PR job."""
        job = AgentJob(
            id=uuid.uuid4().hex[:8],
            kind="solve",
            status="queued",
            title=f"Issue Fix: {issue_url}",
        )
        self._jobs[job.id] = job
        self._emit(
            job,
            "status",
            {"status": "queued", "message": f"Queued issue-to-PR workflow for {issue_url}"},
        )

        task = asyncio.create_task(
            self._run_issue_fix(
                job,
                issue_url,
                sandbox_mode=sandbox_mode,
                test_cmd=test_cmd,
                max_steps=max_steps or self.settings.max_agent_steps,
                use_fallback=use_fallback,
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _run_issue_fix(
        self,
        job: AgentJob,
        issue_url: str,
        *,
        sandbox_mode: SandboxMode,
        test_cmd: str,
        max_steps: int,
        use_fallback: bool,
    ) -> None:
        job.status = "running"
        self._emit(
            job,
            "status",
            {"status": "running", "message": f"Cloning repo and solving {issue_url}..."},
        )
        try:
            router = create_llm_router(self.settings)

            def _on_step(step: AgentStep) -> None:
                job.provider = step.provider
                job.model = step.model
                job.tokens += step.input_tokens + step.output_tokens
                job.cost_usd = round(job.cost_usd + step.cost_usd, 6)
                self._emit(job, "step", step.model_dump())

            async with self._github_factory() as gh:
                workflow = IssueToPRWorkflow(llm=router, github=gh)
                prepared = await workflow.prepare_fix(
                    issue_url,
                    github_token=self.settings.github_token,
                    sandbox_mode=sandbox_mode,
                    test_cmd=test_cmd,
                    max_steps=max_steps,
                    use_fallback_only=use_fallback,
                    on_step=_on_step,
                )

            job.tokens = prepared.solve_result.total_tokens
            job.cost_usd = prepared.solve_result.total_cost_usd
            job.solve_data = prepared.solve_result.model_dump()
            job.fix_data = prepared.model_dump()

            if prepared.changed_files:
                job.status = "awaiting_approval"
            else:
                job.status = "failed"
                job.error = "Agent exited without producing any file modifications."

            save_trace(
                self.settings.trace_dir,
                "dashboard_issue_to_pr",
                {
                    "job_id": job.id,
                    "issue": prepared.issue.ref.full_name,
                    "branch": prepared.branch_name,
                    "status": job.status,
                    "solve_status": prepared.solve_result.status,
                    "tests_passed": prepared.solve_result.tests_passed,
                    "changed_files": prepared.changed_files,
                    "total_tokens": job.tokens,
                    "total_cost_usd": job.cost_usd,
                },
            )
            self._emit(
                job,
                "done",
                {
                    "status": job.status,
                    "branch": prepared.branch_name,
                    "changed_files": prepared.changed_files,
                    "tests_passed": prepared.solve_result.tests_passed,
                },
            )
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            self._emit(job, "error", {"status": "failed", "error": str(exc)})
        finally:
            self._close_streams(job.id)

    def reject_review_job(self, job_id: str, *, reason: str = "") -> AgentJob:
        """Human-in-the-Loop rejection: discard review without posting to GitHub."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")
        if job.status != "awaiting_approval":
            raise ValueError(f"Job '{job_id}' is not awaiting approval.")
        job.status = "rejected"
        self._emit(job, "rejected", {"status": "rejected", "reason": reason})
        return job

    def start_solve_job(
        self,
        repo_path: Path,
        issue_text: str,
        *,
        sandbox_mode: SandboxMode = "auto",
        test_cmd: str = "pytest",
        max_steps: int | None = None,
        use_fallback: bool = False,
    ) -> AgentJob:
        """Queue an autonomous IssueSolverAgent job with live SSE step streaming."""
        short_issue = issue_text.strip().splitlines()[0][:70]
        job = AgentJob(
            id=uuid.uuid4().hex[:8],
            kind="solve",
            status="queued",
            title=f"Solve: {short_issue}",
        )
        self._jobs[job.id] = job
        self._emit(
            job,
            "status",
            {"status": "queued", "message": f"Queued solver on {repo_path.resolve()}"},
        )

        task = asyncio.create_task(
            self._run_solve(
                job,
                repo_path,
                issue_text,
                sandbox_mode=sandbox_mode,
                test_cmd=test_cmd,
                max_steps=max_steps or self.settings.max_agent_steps,
                use_fallback=use_fallback,
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _run_solve(
        self,
        job: AgentJob,
        repo_path: Path,
        issue_text: str,
        *,
        sandbox_mode: SandboxMode,
        test_cmd: str,
        max_steps: int,
        use_fallback: bool,
    ) -> None:
        job.status = "running"
        self._emit(job, "status", {"status": "running", "message": "Starting agent loop..."})
        try:
            sandbox = create_sandbox(repo_path, mode=sandbox_mode)
            router = create_llm_router(self.settings)
            agent = IssueSolverAgent(
                llm=router,
                repo_path=repo_path,
                sandbox=sandbox,
                default_test_command=test_cmd,
                max_steps=max_steps,
            )

            def _on_step(step: AgentStep) -> None:
                job.provider = step.provider
                job.model = step.model
                job.tokens += step.input_tokens + step.output_tokens
                job.cost_usd = round(job.cost_usd + step.cost_usd, 6)
                self._emit(job, "step", step.model_dump())

            result = await agent.solve(
                issue_text,
                use_fallback_only=use_fallback,
                on_step=_on_step,
            )

            job.tokens = result.total_tokens
            job.cost_usd = result.total_cost_usd
            job.solve_data = result.model_dump()
            job.status = "completed" if result.status == "solved" else "failed"

            save_trace(
                self.settings.trace_dir,
                "dashboard_issue_solve",
                {
                    "job_id": job.id,
                    "repo": str(repo_path.resolve()),
                    "status": result.status,
                    "tests_passed": result.tests_passed,
                    "sandbox_mode": result.sandbox_mode,
                    "steps": len(result.steps),
                    "total_tokens": result.total_tokens,
                    "total_cost_usd": result.total_cost_usd,
                },
            )
            self._emit(
                job,
                "done",
                {
                    "status": job.status,
                    "solve_status": result.status,
                    "tests_passed": result.tests_passed,
                },
            )
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            self._emit(job, "error", {"status": "failed", "error": str(exc)})
        finally:
            self._close_streams(job.id)
