"""End-to-end Issue -> Clone -> Branch -> Docker Solve -> HITL Draft PR workflow."""

import uuid
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from pr_agent.agent.loop import AgentStep, IssueSolverAgent, SolveResult
from pr_agent.github import (
    GitHubClient,
    GitHubIssue,
    clone_repo,
    commit_and_push,
    create_branch,
    get_current_branch,
    has_changes,
    list_changed_files,
    make_issue_branch_name,
    parse_issue_url,
)
from pr_agent.llm import LLMRouter
from pr_agent.sandbox import SandboxMode, create_sandbox


class PreparedIssueFix(BaseModel):
    """Represents a solved issue waiting for Human-in-the-Loop Draft PR approval."""

    issue: GitHubIssue
    workspace_dir: str
    base_branch: str
    branch_name: str
    solve_result: SolveResult
    changed_files: list[str] = Field(default_factory=list)
    pr_title: str
    pr_body: str
    commit_sha: str | None = None
    draft_pr_url: str | None = None


def build_draft_pr_body(issue: GitHubIssue, solve_result: SolveResult) -> str:
    """Render a clean Markdown Pull Request body linked to the source issue."""
    test_badge = "PASS" if solve_result.tests_passed else "NOT VERIFIED"
    return "\n".join(
        [
            f"Closes #{issue.ref.number}",
            "",
            "## Summary",
            solve_result.summary,
            "",
            "## Verification",
            f"- **Agent Status:** `{solve_result.status}`",
            f"- **Sandbox:** `{solve_result.sandbox_mode}`",
            f"- **Tests Passed:** `{test_badge}`",
            f"- **Steps / Tokens / Cost:** {len(solve_result.steps)} steps · "
            f"{solve_result.total_tokens:,} tokens · `${solve_result.total_cost_usd:.6f}`",
            "",
            "> Opened as a **Draft PR** by `pr-agent` after Human-in-the-Loop review.",
        ]
    )


class IssueToPRWorkflow:
    """Two-phase workflow: (1) clone & solve in sandbox, (2) push & open Draft PR on approval."""

    def __init__(self, llm: LLMRouter, github: GitHubClient) -> None:
        self.llm = llm
        self.github = github

    async def prepare_fix(
        self,
        issue_url: str,
        *,
        workspace_root: Path = Path(".sandbox_tmp/issue_runs"),
        github_token: str | None = None,
        sandbox_mode: SandboxMode = "auto",
        test_cmd: str = "pytest",
        max_steps: int = 15,
        use_fallback_only: bool = False,
        on_step: Callable[[AgentStep], None] | None = None,
        clone_url_override: str | None = None,
    ) -> PreparedIssueFix:
        """Fetch issue, clone repo, branch, and run IssueSolverAgent without pushing."""
        ref = parse_issue_url(issue_url)
        issue = await self.github.get_issue(ref)

        run_dir = (
            workspace_root.resolve()
            / f"{ref.owner}_{ref.repo}_issue_{ref.number}_{uuid.uuid4().hex[:6]}"
        )
        clone_url = clone_url_override or f"https://github.com/{ref.owner}/{ref.repo}.git"
        repo_dir = await clone_repo(clone_url, run_dir, token=github_token, depth=1)

        base_branch = await get_current_branch(repo_dir)
        branch_name = make_issue_branch_name(ref.number, issue.title)
        await create_branch(repo_dir, branch_name)

        sandbox = create_sandbox(repo_dir, mode=sandbox_mode)
        agent = IssueSolverAgent(
            llm=self.llm,
            repo_path=repo_dir,
            sandbox=sandbox,
            default_test_command=test_cmd,
            max_steps=max_steps,
        )

        prompt = f"# Issue #{ref.number}: {issue.title}\n\n{issue.body}"
        solve_result = await agent.solve(
            prompt,
            use_fallback_only=use_fallback_only,
            on_step=on_step,
        )

        files = await list_changed_files(repo_dir)
        pr_title = f"Fix #{ref.number}: {issue.title}"
        pr_body = build_draft_pr_body(issue, solve_result)

        return PreparedIssueFix(
            issue=issue,
            workspace_dir=str(repo_dir),
            base_branch=base_branch,
            branch_name=branch_name,
            solve_result=solve_result,
            changed_files=files,
            pr_title=pr_title,
            pr_body=pr_body,
        )

    async def publish_draft_pr(
        self,
        prepared: PreparedIssueFix,
        *,
        github_token: str | None = None,
        draft: bool = True,
    ) -> PreparedIssueFix:
        """Commit, push branch, and open a Draft PR on GitHub (Human-in-the-Loop action)."""
        repo_dir = Path(prepared.workspace_dir)
        if not repo_dir.exists():
            raise RuntimeError(f"Workspace directory no longer exists: {repo_dir}")
        if not await has_changes(repo_dir):
            raise RuntimeError("No modified or new files found in workspace to publish.")

        commit_sha = await commit_and_push(
            repo_dir,
            branch_name=prepared.branch_name,
            commit_message=prepared.pr_title,
            token=github_token,
        )

        draft_url = await self.github.create_pull_request(
            prepared.issue.ref.owner,
            prepared.issue.ref.repo,
            title=prepared.pr_title,
            body=prepared.pr_body,
            head=prepared.branch_name,
            base=prepared.base_branch,
            draft=draft,
        )

        return prepared.model_copy(
            update={"commit_sha": commit_sha, "draft_pr_url": draft_url}
        )
