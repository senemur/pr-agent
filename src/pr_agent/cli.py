"""Command-line interface for PR Agent."""

import asyncio
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_agent import __version__
from pr_agent.agent import (
    AgentStep,
    IssueSolverAgent,
    IssueToPRWorkflow,
    PreparedIssueFix,
    PRReviewer,
    ReviewRunResult,
    SolveResult,
)
from pr_agent.config import get_settings
from pr_agent.evals import (
    EvalReport,
    EvalTaskResult,
    get_eval_tasks,
    load_eval_report,
    render_comparison_markdown,
    run_eval_suite,
    save_eval_report,
)
from pr_agent.github import GitHubAPIError, GitHubClient, GitOperationError, parse_issue_url
from pr_agent.llm import LLMError, Message, create_llm_router
from pr_agent.sandbox import SandboxMode, create_sandbox
from pr_agent.tracing import save_trace

app = typer.Typer(
    name="pr-agent",
    help="Autonomous PR reviewer and issue-solving AI coding agent.",
    no_args_is_help=True,
)
console = Console()


class _PingResult(BaseModel):
    status: Literal["ok"]
    summary: str = Field(description="A short one-sentence greeting confirming readiness.")


@app.command()
def version() -> None:
    """Show the current version."""
    console.print(f"pr-agent v{__version__}")


@app.command()
def doctor() -> None:
    """Check environment configuration and configured providers."""
    settings = get_settings()

    table = Table(title="PR Agent Environment Check")
    table.add_column("Component", style="cyan")
    table.add_column("Status")
    table.add_column("Details", style="dim")

    table.add_row(
        "Gemini (Primary)",
        "[green]Configured[/green]" if settings.has_gemini else "[yellow]Missing API key[/yellow]",
        f"model={settings.gemini_model}",
    )
    table.add_row(
        "Fallback Provider",
        "[green]Configured[/green]" if settings.has_fallback else "[dim]Not set (optional)[/dim]",
        f"model={settings.fallback_model or '-'} | url={settings.fallback_base_url or '-'}",
    )
    table.add_row(
        "GitHub Token",
        "[green]Configured[/green]" if settings.github_token else "[yellow]Not set[/yellow]",
        "Public repos work without token (lower rate limit); required for comments/PRs",
    )
    table.add_row(
        "Guardrails",
        "[green]Ready[/green]",
        f"max_steps={settings.max_agent_steps} | trace_dir={settings.trace_dir}",
    )

    console.print(table)


@app.command()
def ping(
    provider: str = typer.Option(
        "primary",
        "--provider",
        "-p",
        help="Which provider to test: 'primary' (with fallback) or 'fallback'.",
    ),
) -> None:
    """Send a live structured-output health check to the configured LLM provider."""
    settings = get_settings()
    if provider not in {"primary", "fallback"}:
        console.print("[red]Invalid --provider. Choose 'primary' or 'fallback'.[/red]")
        raise typer.Exit(code=1)

    async def _run() -> None:
        router = create_llm_router(settings)
        response = await router.complete(
            [
                Message(role="system", content="You are a concise health-check assistant."),
                Message(
                    role="user",
                    content="Reply with status 'ok' and a short confirmation message.",
                ),
            ],
            response_schema=_PingResult,
            use_fallback_only=(provider == "fallback"),
        )
        parsed: _PingResult = response.parsed
        console.print(
            f"[green]OK[/green] provider=[cyan]{response.provider}[/cyan] "
            f"model=[cyan]{response.model}[/cyan] "
            f"latency=[yellow]{response.latency_ms}ms[/yellow] "
            f"tokens=[magenta]{response.usage.total_tokens}[/magenta] "
            f"cost=[green]${response.usage.estimated_cost_usd:.6f}[/green]"
        )
        console.print(f"Structured output: {parsed.model_dump()}")

    try:
        asyncio.run(_run())
    except LLMError as exc:
        console.print(f"[red]LLM call failed ({exc.provider}):[/red] {exc}")
        raise typer.Exit(code=1) from exc


def _render_review(result: ReviewRunResult, trace_path: Path) -> None:
    risk_color = {"low": "green", "medium": "yellow", "high": "red"}[result.report.risk_level]
    severity_color = {"critical": "red", "warning": "yellow", "suggestion": "cyan"}

    console.print(
        Panel(
            f"[bold]{result.pr.title}[/bold]\n"
            f"PR: [cyan]{result.pr.ref.full_name}[/cyan] by [dim]{result.pr.author}[/dim] "
            f"(`{result.pr.head_branch}` -> `{result.pr.base_branch}`)\n"
            f"Risk: [{risk_color}]{result.report.risk_level.upper()}[/{risk_color}] | "
            f"Reviewed files: {len(result.context.included_files)} | "
            f"Skipped: {len(result.context.skipped_files)}\n\n"
            f"{result.report.summary}",
            title="PR Review Summary",
            border_style=risk_color,
        )
    )

    if result.report.praise:
        praise_text = "\n".join(f"• {item}" for item in result.report.praise)
        console.print(Panel(praise_text, title="What Looks Good", border_style="green"))

    if result.report.findings:
        table = Table(title=f"Findings ({len(result.report.findings)})", show_lines=True)
        table.add_column("Severity", width=11)
        table.add_column("Location", style="cyan")
        table.add_column("Details")

        for finding in result.report.findings:
            color = severity_color[finding.severity]
            loc = f"{finding.file}:{finding.line}" if finding.line else finding.file
            detail = f"[bold]{finding.title}[/bold] ({finding.category})\n{finding.explanation}"
            if finding.suggestion:
                detail += f"\n[green]Suggestion:[/green] {finding.suggestion}"
            table.add_row(f"[{color}]{finding.severity.upper()}[/{color}]", loc, detail)

        console.print(table)
    else:
        console.print("[green]No issues found! This PR looks clean.[/green]")

    resp = result.llm_response
    console.print(
        f"[dim]provider={resp.provider} model={resp.model} "
        f"latency={resp.latency_ms}ms tokens={resp.usage.total_tokens} "
        f"cost=${resp.usage.estimated_cost_usd:.6f} "
        f"inline_grounded={len(result.inline_comments)} "
        f"trace={trace_path}[/dim]"
    )
    if result.posted_review_url:
        console.print(f"[green]Posted review to GitHub:[/green] {result.posted_review_url}")


@app.command()
def review(
    pr_url: str = typer.Argument(
        ...,
        help="GitHub PR URL (https://github.com/owner/repo/pull/123) or 'owner/repo#123'.",
    ),
    post: bool = typer.Option(
        False,
        "--post",
        help="Post the review comments directly to GitHub (requires GITHUB_TOKEN).",
    ),
    fallback: bool = typer.Option(
        False,
        "--fallback",
        help="Use the configured fallback LLM provider instead of primary.",
    ),
    json_out: Annotated[
        Path | None,
        typer.Option(
            "--json-out",
            help="Optional path to save the structured review report as JSON.",
        ),
    ] = None,
) -> None:
    """Fetch a GitHub Pull Request and run an automated structured code review."""
    settings = get_settings()

    async def _run() -> ReviewRunResult:
        router = create_llm_router(settings)
        async with GitHubClient(token=settings.github_token) as gh:
            reviewer = PRReviewer(llm=router, github=gh)
            return await reviewer.review_pr(
                pr_url,
                post_to_github=post,
                use_fallback_only=fallback,
            )

    try:
        with console.status(f"Reviewing {pr_url}..."):
            result = asyncio.run(_run())
    except (ValueError, GitHubAPIError, LLMError) as exc:
        console.print(f"[red]Review failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    trace_path = save_trace(
        settings.trace_dir,
        "pr_review",
        {
            "pr": result.pr.ref.full_name,
            "html_url": result.pr.html_url,
            "provider": result.llm_response.provider,
            "model": result.llm_response.model,
            "latency_ms": result.llm_response.latency_ms,
            "usage": result.llm_response.usage.model_dump(),
            "risk_level": result.report.risk_level,
            "findings_count": len(result.report.findings),
            "inline_comments_grounded": len(result.inline_comments),
            "posted_review_url": result.posted_review_url,
            "report": result.report.model_dump(),
        },
    )

    if json_out is not None:
        json_out.write_text(result.report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[dim]Saved JSON report to {json_out}[/dim]")

    _render_review(result, trace_path)


@app.command()
def solve(
    repo: Annotated[
        Path,
        typer.Option("--repo", "-r", help="Path to the local git repository to work on."),
    ],
    issue: Annotated[
        str | None,
        typer.Option("--issue", "-i", help="Inline issue/bug description to solve."),
    ] = None,
    issue_url: Annotated[
        str | None,
        typer.Option(
            "--issue-url",
            help="GitHub issue URL or 'owner/repo#12' to fetch as the task description.",
        ),
    ] = None,
    test_cmd: Annotated[
        str,
        typer.Option("--test-cmd", help="Default test command inside the sandbox."),
    ] = "pytest",
    sandbox_mode: Annotated[
        SandboxMode,
        typer.Option("--sandbox", help="Execution sandbox: 'auto', 'docker', or 'local'."),
    ] = "auto",
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Override maximum agent loop steps."),
    ] = None,
    fallback: Annotated[
        bool,
        typer.Option("--fallback", help="Use fallback LLM provider instead of primary."),
    ] = False,
) -> None:
    """Autonomously diagnose and fix an issue in a local repository with sandboxed test runs."""
    if not issue and not issue_url:
        console.print("[red]Provide either --issue or --issue-url.[/red]")
        raise typer.Exit(code=1)
    if not repo.exists() or not repo.is_dir():
        console.print(f"[red]Repository directory not found:[/red] {repo}")
        raise typer.Exit(code=1)

    settings = get_settings()
    steps_limit = max_steps or settings.max_agent_steps

    def _on_step(step: AgentStep) -> None:
        calls = ", ".join(
            f"{tc.name}({'ok' if tc.ok else 'err'})" for tc in step.tool_calls
        ) or "(text only)"
        tokens = step.input_tokens + step.output_tokens
        console.print(
            f"  [cyan]Step {step.step}[/cyan] \\[{step.provider}/{step.model}] "
            f"{calls} [dim]({step.latency_ms}ms, {tokens} tok)[/dim]"
        )

    async def _run() -> SolveResult:
        task_text = issue or ""
        if issue_url:
            ref = parse_issue_url(issue_url)
            async with GitHubClient(token=settings.github_token) as gh:
                gh_issue = await gh.get_issue(ref)
            task_text = f"# {gh_issue.title}\n\n{gh_issue.body}"

        sandbox = create_sandbox(repo, mode=sandbox_mode)
        console.print(
            f"[bold]Starting IssueSolverAgent[/bold] repo=[cyan]{repo.resolve()}[/cyan] "
            f"sandbox=[yellow]{sandbox.mode}[/yellow] max_steps={steps_limit}"
        )
        router = create_llm_router(settings)
        agent = IssueSolverAgent(
            llm=router,
            repo_path=repo,
            sandbox=sandbox,
            default_test_command=test_cmd,
            max_steps=steps_limit,
        )
        return await agent.solve(
            task_text,
            use_fallback_only=fallback,
            on_step=_on_step,
        )

    try:
        result = asyncio.run(_run())
    except (ValueError, RuntimeError, GitHubAPIError, LLMError) as exc:
        console.print(f"[red]Solve failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    trace_path = save_trace(
        settings.trace_dir,
        "issue_solve",
        {
            "repo": str(repo.resolve()),
            "issue_url": issue_url,
            "status": result.status,
            "tests_passed": result.tests_passed,
            "sandbox_mode": result.sandbox_mode,
            "total_steps": len(result.steps),
            "total_tokens": result.total_tokens,
            "total_cost_usd": result.total_cost_usd,
            "summary": result.summary,
            "git_diff": result.git_diff,
            "steps": [s.model_dump() for s in result.steps],
        },
    )

    color = "green" if result.status == "solved" else "yellow"
    console.print(
        Panel(
            f"Status: [{color}]{result.status.upper()}[/{color}] | "
            f"Tests passed: {result.tests_passed} | "
            f"Steps: {len(result.steps)} | "
            f"Sandbox: {result.sandbox_mode}\n\n"
            f"{result.summary}",
            title="Issue Solver Result",
            border_style=color,
        )
    )
    if result.git_diff:
        console.print(Panel(result.git_diff, title="Generated git diff", border_style="cyan"))
    console.print(
        f"[dim]tokens={result.total_tokens} cost=${result.total_cost_usd:.6f} "
        f"trace={trace_path}[/dim]"
    )


@app.command()
def fix(
    issue_url: Annotated[
        str,
        typer.Argument(..., help="GitHub Issue URL or 'owner/repo#42' to clone and fix."),
    ],
    sandbox_mode: Annotated[
        SandboxMode,
        typer.Option("--sandbox", help="Execution sandbox: 'auto', 'docker', or 'local'."),
    ] = "auto",
    test_cmd: Annotated[
        str,
        typer.Option("--test-cmd", help="Default test command inside the sandbox."),
    ] = "pytest",
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Override maximum agent loop steps."),
    ] = None,
    open_pr: Annotated[
        bool,
        typer.Option(
            "--open-pr",
            help="Commit, push branch, and open a Draft PR on GitHub (requires GITHUB_TOKEN).",
        ),
    ] = False,
    fallback: Annotated[
        bool,
        typer.Option("--fallback", help="Use fallback LLM provider instead of primary."),
    ] = False,
) -> None:
    """End-to-end GitHub Issue -> Clone -> Branch -> Sandbox Fix -> Optional Draft PR."""
    settings = get_settings()
    steps_limit = max_steps or settings.max_agent_steps

    def _on_step(step: AgentStep) -> None:
        calls = ", ".join(
            f"{tc.name}({'ok' if tc.ok else 'err'})" for tc in step.tool_calls
        ) or "(text only)"
        tokens = step.input_tokens + step.output_tokens
        console.print(
            f"  [cyan]Step {step.step}[/cyan] \\[{step.provider}/{step.model}] "
            f"{calls} [dim]({step.latency_ms}ms, {tokens} tok)[/dim]"
        )

    async def _run() -> PreparedIssueFix:
        router = create_llm_router(settings)
        async with GitHubClient(token=settings.github_token) as gh:
            workflow = IssueToPRWorkflow(llm=router, github=gh)
            console.print(
                f"[bold]Starting Issue-to-PR Workflow[/bold] issue=[cyan]{issue_url}[/cyan] "
                f"sandbox=[yellow]{sandbox_mode}[/yellow] max_steps={steps_limit}"
            )
            prepared = await workflow.prepare_fix(
                issue_url,
                github_token=settings.github_token,
                sandbox_mode=sandbox_mode,
                test_cmd=test_cmd,
                max_steps=steps_limit,
                use_fallback_only=fallback,
                on_step=_on_step,
            )
            if open_pr and prepared.changed_files:
                prepared = await workflow.publish_draft_pr(
                    prepared,
                    github_token=settings.github_token,
                    draft=True,
                )
            return prepared

    try:
        prepared = asyncio.run(_run())
    except (ValueError, RuntimeError, GitHubAPIError, GitOperationError, LLMError) as exc:
        console.print(f"[red]Issue-to-PR workflow failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    res = prepared.solve_result
    trace_path = save_trace(
        settings.trace_dir,
        "issue_to_pr",
        {
            "issue": prepared.issue.ref.full_name,
            "branch": prepared.branch_name,
            "base_branch": prepared.base_branch,
            "changed_files": prepared.changed_files,
            "status": res.status,
            "tests_passed": res.tests_passed,
            "commit_sha": prepared.commit_sha,
            "draft_pr_url": prepared.draft_pr_url,
            "total_tokens": res.total_tokens,
            "total_cost_usd": res.total_cost_usd,
        },
    )

    color = "green" if res.status == "solved" else "yellow"
    console.print(
        Panel(
            f"Issue: [cyan]{prepared.issue.ref.full_name}[/cyan] — {prepared.issue.title}\n"
            f"Branch: [magenta]{prepared.branch_name}[/magenta] -> {prepared.base_branch}\n"
            f"Status: [{color}]{res.status.upper()}[/{color}] | "
            f"Tests passed: {res.tests_passed} | "
            f"Changed files: {', '.join(prepared.changed_files) or 'none'}\n\n"
            f"{res.summary}",
            title="Issue-to-PR Workflow Result",
            border_style=color,
        )
    )
    if res.git_diff:
        console.print(Panel(res.git_diff, title="Generated git diff", border_style="cyan"))
    if prepared.draft_pr_url:
        console.print(
            f"[green]Opened Draft PR ({prepared.commit_sha}):[/green] {prepared.draft_pr_url}"
        )
    elif prepared.changed_files:
        console.print(
            f"[yellow]Dry-run mode (not pushed).[/yellow] Workspace: {prepared.workspace_dir}\n"
            "Re-run with [bold]--open-pr[/bold] or use the Control Plane Dashboard to approve."
        )
    console.print(
        f"[dim]tokens={res.total_tokens} cost=${res.total_cost_usd:.6f} trace={trace_path}[/dim]"
    )


@app.command(name="eval")
def run_eval(
    tasks: Annotated[
        str | None,
        typer.Option("--tasks", help="Comma-separated task IDs to run (default: all 10 tasks)."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="Optional maximum number of tasks to run."),
    ] = None,
    sandbox_mode: Annotated[
        SandboxMode,
        typer.Option("--sandbox", help="Sandbox mode: 'auto', 'docker', or 'local'."),
    ] = "auto",
    max_steps: Annotated[
        int,
        typer.Option("--max-steps", help="Maximum agent steps per task."),
    ] = 12,
    fallback: Annotated[
        bool,
        typer.Option("--fallback", help="Benchmark the configured fallback model."),
    ] = False,
    label: Annotated[
        str | None,
        typer.Option("--label", help="Custom label for this benchmark run."),
    ] = None,
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Directory where JSON and Markdown reports are saved."),
    ] = Path("evals/results"),
) -> None:
    """Run the Mini SWE-bench hidden-grader evaluation suite and export metrics."""
    settings = get_settings()
    task_ids = [t.strip() for t in tasks.split(",") if t.strip()] if tasks else None
    try:
        selected = get_eval_tasks(task_ids)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if limit is not None:
        selected = selected[:limit]

    run_label = label or ("fallback" if fallback else "primary")

    def _on_task_done(res: EvalTaskResult, idx: int, total: int) -> None:
        badge = "[green]PASS[/green]" if res.passed else (
            "[red]FAIL (FP)[/red]" if res.false_positive else "[red]FAIL[/red]"
        )
        console.print(
            f"  [{idx}/{total}] [cyan]{res.task_id}[/cyan] -> {badge} "
            f"[dim](steps={res.steps}, {res.duration_s}s, {res.total_tokens} tok, "
            f"${res.total_cost_usd:.5f})[/dim]"
        )

    async def _run() -> EvalReport:
        router = create_llm_router(settings)
        console.print(
            f"[bold]Running Mini SWE-bench Eval[/bold] tasks={len(selected)} "
            f"label=[cyan]{run_label}[/cyan] sandbox=[yellow]{sandbox_mode}[/yellow]"
        )
        return await run_eval_suite(
            selected,
            router,
            label=run_label,
            sandbox_mode=sandbox_mode,
            max_steps=max_steps,
            use_fallback_only=fallback,
            on_task_done=_on_task_done,
        )

    try:
        report = asyncio.run(_run())
    except (RuntimeError, LLMError) as exc:
        console.print(f"[red]Eval failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    json_path, md_path = save_eval_report(report, out_dir)
    console.print(
        Panel(
            f"Model: [cyan]{report.model}[/cyan] ({report.provider}) | "
            f"Sandbox: {report.sandbox_mode}\n"
            f"Pass@1 (Hidden Grader): [bold green]{report.passed_count}/{report.total_tasks} "
            f"({report.pass_at_1_pct}%)[/bold green] | "
            f"False Positives: {report.false_positive_count}\n"
            f"Avg Steps: {report.avg_steps} | Avg Time: {report.avg_duration_s}s | "
            f"Total Cost: ${report.total_cost_usd:.6f}\n"
            f"Reports saved: {json_path} & {md_path}",
            title=f"Eval Summary — {report.label}",
            border_style="green" if report.pass_at_1_pct >= 70 else "yellow",
        )
    )


@app.command(name="eval-compare")
def eval_compare(
    report_files: Annotated[
        list[Path],
        typer.Argument(..., help="Two or more saved eval JSON report paths to compare."),
    ],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional Markdown file path to save the comparison table."),
    ] = None,
) -> None:
    """Compare two or more saved eval JSON reports side-by-side."""
    reports = [load_eval_report(p) for p in report_files]
    md = render_comparison_markdown(reports)
    console.print(md)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        console.print(f"[green]Saved comparison table to {out}[/green]")


@app.command()
def serve(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host for the web dashboard and webhook server."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", help="Port for the web dashboard and webhook server."),
    ] = 8000,
) -> None:
    """Launch the AI-Native Control Plane Dashboard, SSE stream, and GitHub Webhook server."""
    import uvicorn

    from pr_agent.api import create_app

    console.print(
        f"[bold green]PR Agent Control Plane[/bold green] running at "
        f"[cyan]http://{host}:{port}[/cyan] (Webhook: [dim]POST /webhooks/github[/dim])"
    )
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    app()
