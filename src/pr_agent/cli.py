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
from pr_agent.agent import PRReviewer, ReviewRunResult
from pr_agent.config import get_settings
from pr_agent.github import GitHubAPIError, GitHubClient
from pr_agent.llm import LLMError, Message, create_llm_router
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


if __name__ == "__main__":
    app()
