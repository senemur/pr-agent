"""Mini SWE-bench evaluation harness with anti-tampering hidden grading tests."""

import asyncio
import json
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from pr_agent.agent import IssueSolverAgent
from pr_agent.evals.tasks import EvalTask
from pr_agent.llm import LLMRouter
from pr_agent.sandbox import SandboxMode, create_sandbox


class EvalTaskResult(BaseModel):
    """Per-task outcome graded by held-out hidden tests."""

    task_id: str
    title: str
    category: str
    difficulty: str
    passed: bool
    agent_status: str
    agent_claimed_passed: bool
    false_positive: bool
    steps: int
    duration_s: float
    total_tokens: int
    total_cost_usd: float
    provider: str
    model: str
    sandbox_mode: str
    grader_exit_code: int
    grader_output_preview: str = ""
    git_diff: str = ""


class EvalReport(BaseModel):
    """Aggregated benchmark metrics across a suite of evaluation tasks."""

    label: str
    timestamp_utc: str
    provider: str
    model: str
    sandbox_mode: str
    total_tasks: int
    passed_count: int
    pass_at_1_pct: float
    false_positive_count: int
    avg_steps: float
    avg_duration_s: float
    total_tokens: int
    total_cost_usd: float
    results: list[EvalTaskResult] = Field(default_factory=list)


async def _init_temp_repo(repo_dir: Path, files: dict[str, str]) -> None:
    """Write starter repo files and initialize a clean git commit."""
    for rel_path, content in files.items():
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        [
            "git",
            "-c",
            "user.name=eval-bot",
            "-c",
            "user.email=eval@local",
            "commit",
            "-q",
            "-m",
            "initial buggy snapshot",
        ],
    ):
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(repo_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()


async def run_single_eval_task(
    task: EvalTask,
    llm: LLMRouter,
    *,
    sandbox_mode: SandboxMode = "auto",
    max_steps: int = 12,
    use_fallback_only: bool = False,
) -> EvalTaskResult:
    """Run IssueSolverAgent on an isolated temp repo and grade with hidden tests."""
    start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"pr_eval_{task.id}_") as tmp_dir:
        repo_dir = Path(tmp_dir)
        await _init_temp_repo(repo_dir, task.repo_files)

        sandbox = create_sandbox(repo_dir, mode=sandbox_mode)
        agent = IssueSolverAgent(
            llm=llm,
            repo_path=repo_dir,
            sandbox=sandbox,
            default_test_command=task.test_command,
            max_steps=max_steps,
        )

        solve_result = await agent.solve(
            task.issue_description,
            use_fallback_only=use_fallback_only,
        )

        # Anti-tampering hidden grader: inject held-out tests ONLY after agent finishes
        hidden_file = repo_dir / "_hidden_eval_test.py"
        hidden_file.write_text(task.hidden_tests, encoding="utf-8")
        grade_res = await sandbox.run("pytest -q _hidden_eval_test.py", timeout_seconds=60)

        duration_s = round(time.perf_counter() - start, 2)
        passed = grade_res.succeeded
        false_positive = solve_result.tests_passed and not passed

        provider = (
            solve_result.steps[-1].provider if solve_result.steps else "unknown"
        )
        model = solve_result.steps[-1].model if solve_result.steps else "unknown"

        grader_preview = (grade_res.stdout + "\n" + grade_res.stderr).strip()[:500]
        return EvalTaskResult(
            task_id=task.id,
            title=task.title,
            category=task.category,
            difficulty=task.difficulty,
            passed=passed,
            agent_status=solve_result.status,
            agent_claimed_passed=solve_result.tests_passed,
            false_positive=false_positive,
            steps=len(solve_result.steps),
            duration_s=duration_s,
            total_tokens=solve_result.total_tokens,
            total_cost_usd=solve_result.total_cost_usd,
            provider=provider,
            model=model,
            sandbox_mode=sandbox.mode,
            grader_exit_code=grade_res.exit_code,
            grader_output_preview=grader_preview,
            git_diff=solve_result.git_diff,
        )


async def run_eval_suite(
    tasks: list[EvalTask],
    llm: LLMRouter,
    *,
    label: str = "default",
    sandbox_mode: SandboxMode = "auto",
    max_steps: int = 12,
    use_fallback_only: bool = False,
    on_task_done: Callable[[EvalTaskResult, int, int], None] | None = None,
) -> EvalReport:
    """Execute a suite of evaluation tasks sequentially and compute aggregate metrics."""
    results: list[EvalTaskResult] = []
    total = len(tasks)

    for idx, task in enumerate(tasks, start=1):
        res = await run_single_eval_task(
            task,
            llm,
            sandbox_mode=sandbox_mode,
            max_steps=max_steps,
            use_fallback_only=use_fallback_only,
        )
        results.append(res)
        if on_task_done:
            on_task_done(res, idx, total)

    passed_count = sum(1 for r in results if r.passed)
    fp_count = sum(1 for r in results if r.false_positive)
    pass_at_1 = round((passed_count / total) * 100.0, 1) if total else 0.0
    avg_steps = round(sum(r.steps for r in results) / total, 2) if total else 0.0
    avg_dur = round(sum(r.duration_s for r in results) / total, 2) if total else 0.0
    total_tokens = sum(r.total_tokens for r in results)
    total_cost = round(sum(r.total_cost_usd for r in results), 6)

    target_provider = llm.fallback if (use_fallback_only and llm.fallback) else llm.primary
    actual_sandbox = results[0].sandbox_mode if results else sandbox_mode

    return EvalReport(
        label=label,
        timestamp_utc=datetime.now(UTC).isoformat(),
        provider=target_provider.provider_name,
        model=target_provider.model,
        sandbox_mode=actual_sandbox,
        total_tasks=total,
        passed_count=passed_count,
        pass_at_1_pct=pass_at_1,
        false_positive_count=fp_count,
        avg_steps=avg_steps,
        avg_duration_s=avg_dur,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        results=results,
    )


def render_markdown_report(report: EvalReport) -> str:
    """Format a single EvalReport as a README-ready Markdown document."""
    lines = [
        f"# Eval Report — {report.label} (`{report.model}`)",
        "",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        f"- **Provider / Model:** `{report.provider}` / `{report.model}`",
        f"- **Sandbox:** `{report.sandbox_mode}`",
        f"- **Pass@1 (Hidden Grader):** **{report.passed_count}/{report.total_tasks} "
        f"({report.pass_at_1_pct}%)**",
        f"- **False Positives:** {report.false_positive_count}",
        f"- **Avg Steps / Task:** {report.avg_steps}",
        f"- **Avg Duration / Task:** {report.avg_duration_s}s",
        (
            f"- **Total Tokens / Cost:** {report.total_tokens:,} tokens "
            f"(`${report.total_cost_usd:.6f}`)"
        ),
        "",
        "| Task | Category | Difficulty | Hidden Grader | Steps | Duration | Tokens | Cost |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in report.results:
        status = "PASS" if r.passed else ("FAIL (FP)" if r.false_positive else "FAIL")
        lines.append(
            f"| `{r.task_id}` | {r.category} | {r.difficulty} | **{status}** | "
            f"{r.steps} | {r.duration_s}s | {r.total_tokens:,} | `${r.total_cost_usd:.5f}` |"
        )
    return "\n".join(lines) + "\n"


def render_comparison_markdown(reports: list[EvalReport]) -> str:
    """Format side-by-side comparison Markdown table across multiple model runs."""
    lines = [
        "# Model Benchmark Comparison",
        "",
        "| Run Label | Model | Sandbox | Pass@1 | False Positives | Avg Steps | Avg Time | "
        "Total Tokens | Total Cost |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        lines.append(
            f"| {r.label} | `{r.model}` | `{r.sandbox_mode}` | "
            f"**{r.passed_count}/{r.total_tasks} ({r.pass_at_1_pct}%)** | "
            f"{r.false_positive_count} | {r.avg_steps} | {r.avg_duration_s}s | "
            f"{r.total_tokens:,} | `${r.total_cost_usd:.6f}` |"
        )
    return "\n".join(lines) + "\n"


def save_eval_report(report: EvalReport, out_dir: Path) -> tuple[Path, Path]:
    """Save EvalReport as both JSON and Markdown under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_label = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in report.label)
    json_path = out_dir / f"{ts}_{safe_label}.json"
    md_path = out_dir / f"{ts}_{safe_label}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def load_eval_report(path: Path) -> EvalReport:
    """Load a saved EvalReport JSON file."""
    return EvalReport.model_validate(json.loads(path.read_text(encoding="utf-8")))
