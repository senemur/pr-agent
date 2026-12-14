"""Command-line interface for PR Agent."""

import asyncio
from typing import Literal

import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from pr_agent import __version__
from pr_agent.config import get_settings
from pr_agent.llm import LLMError, Message, create_llm_router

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


if __name__ == "__main__":
    app()
