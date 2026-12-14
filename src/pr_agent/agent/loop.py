"""Custom from-scratch tool-calling Agent Loop for autonomous issue solving."""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from pr_agent.llm import LLMRouter, Message
from pr_agent.sandbox import SandboxRunner
from pr_agent.tools import build_repo_tool_registry

SolveStatus = Literal["solved", "max_steps", "budget_exceeded", "failed"]

_SOLVER_SYSTEM_PROMPT = """\
You are an autonomous senior software engineer resolving a bug or feature issue in a repository.

Workflow:
1. Explore first: use `list_files` and `search_code` to locate relevant files and tests.
2. Read carefully: use `read_file` before making any edits.
3. Reproduce: run `run_tests` early to see the failing test or current test behavior.
4. Fix minimally: make clean, targeted edits with `edit_file` (or `write_file` for new files).
   Add or update a test covering the issue if none exists.
5. Verify: ALWAYS run `run_tests` AFTER your final edit and inspect `git_diff`.
6. Finish: call `finish(summary=..., tests_passed=...)` once tests pass and the diff is clean.

Rules:
- Never guess file contents or line numbers—read files first.
- Keep edits minimal and idiomatic; do not refactor unrelated code.
- If a tool returns an ERROR, diagnose why and adjust your next step.
"""


class ToolCallRecord(BaseModel):
    """Trace record for a single tool invocation inside an agent step."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    output_preview: str = ""


class AgentStep(BaseModel):
    """Trace record for one LLM -> Tool iteration."""

    step: int
    provider: str
    model: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    assistant_text: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class SolveResult(BaseModel):
    """Final structured outcome of an IssueSolverAgent run."""

    status: SolveStatus
    summary: str
    tests_passed: bool = False
    git_diff: str = ""
    sandbox_mode: str = "local"
    steps: list[AgentStep] = Field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0


async def _capture_git_diff(repo_path: Path) -> str:
    """Capture current tracked git diff for final reporting."""
    proc = await asyncio.create_subprocess_exec(
        "git",
        "diff",
        cwd=str(repo_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, _ = await proc.communicate()
    if proc.returncode != 0:
        return ""
    return stdout_b.decode("utf-8", errors="replace").strip()


class IssueSolverAgent:
    """Iterative tool-calling coding agent with loop, budget, and verification guardrails."""

    def __init__(
        self,
        llm: LLMRouter,
        repo_path: Path,
        sandbox: SandboxRunner,
        *,
        default_test_command: str = "pytest",
        max_steps: int = 15,
        max_cost_usd: float = 0.50,
    ) -> None:
        self.llm = llm
        self.repo_path = repo_path.resolve()
        self.sandbox = sandbox
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.registry = build_repo_tool_registry(
            self.repo_path,
            sandbox,
            default_test_command=default_test_command,
        )

    async def solve(
        self,
        issue_description: str,
        *,
        use_fallback_only: bool = False,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> SolveResult:
        """Run the agent loop until the issue is solved or a guardrail stops execution."""
        messages: list[Message] = [
            Message(role="system", content=_SOLVER_SYSTEM_PROMPT),
            Message(
                role="user",
                content=(
                    f"## Issue to Resolve\n{issue_description.strip()}\n\n"
                    "Start by inspecting the repository and running tests."
                ),
            ),
        ]
        tool_defs = self.registry.definitions()

        steps: list[AgentStep] = []
        total_tokens = 0
        total_cost = 0.0

        # Guardrail state
        last_signature: str | None = None
        repeat_count = 0
        edits_since_last_test = False
        tests_ever_ran = False
        verification_nudge_sent = False

        for step_num in range(1, self.max_steps + 1):
            if total_cost >= self.max_cost_usd:
                diff = await _capture_git_diff(self.repo_path)
                return SolveResult(
                    status="budget_exceeded",
                    summary=f"Stopped: cost budget (${self.max_cost_usd:.2f}) reached.",
                    tests_passed=False,
                    git_diff=diff,
                    sandbox_mode=self.sandbox.mode,
                    steps=steps,
                    total_tokens=total_tokens,
                    total_cost_usd=round(total_cost, 6),
                )

            response = await self.llm.complete(
                messages,
                tools=tool_defs,
                temperature=0.0,
                use_fallback_only=use_fallback_only,
            )
            total_tokens += response.usage.total_tokens
            total_cost += response.usage.estimated_cost_usd

            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            step_record = AgentStep(
                step=step_num,
                provider=response.provider,
                model=response.model,
                latency_ms=response.latency_ms,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=response.usage.estimated_cost_usd,
                assistant_text=response.content,
            )

            # If model responded with plain text and no tool calls, nudge it to act or finish
            if not response.has_tool_calls:
                steps.append(step_record)
                if on_step:
                    on_step(step_record)
                messages.append(
                    Message(
                        role="user",
                        content=(
                            "Please call a tool to continue working, or call `finish` "
                            "if you have already verified the fix with tests."
                        ),
                    )
                )
                continue

            finished_summary: str | None = None
            finished_tests_passed = False

            for tc in response.tool_calls:
                # Verification Gate: block premature finish if edits happened after last test run
                if (
                    tc.name == "finish"
                    and (edits_since_last_test or not tests_ever_ran)
                    and not verification_nudge_sent
                ):
                    verification_nudge_sent = True
                    gate_msg = (
                        "VERIFICATION GATE: You have not run `run_tests` after your latest "
                        "edits. Run `run_tests` now to verify your fix before calling `finish`."
                    )
                    step_record.tool_calls.append(
                        ToolCallRecord(
                            name=tc.name,
                            arguments=tc.arguments,
                            ok=False,
                            output_preview=gate_msg,
                        )
                    )
                    messages.append(
                        Message(
                            role="tool",
                            tool_call_id=tc.id,
                            name=tc.name,
                            content=gate_msg,
                        )
                    )
                    continue

                exec_result = await self.registry.execute(tc.name, tc.arguments)
                preview = exec_result.output[:300].replace("\n", " ")
                step_record.tool_calls.append(
                    ToolCallRecord(
                        name=tc.name,
                        arguments=tc.arguments,
                        ok=exec_result.ok,
                        output_preview=preview,
                    )
                )
                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=exec_result.output,
                    )
                )

                # Track edit/test state for the verification gate
                if tc.name in {"edit_file", "write_file"} and exec_result.ok:
                    edits_since_last_test = True
                    verification_nudge_sent = False
                elif tc.name == "run_tests":
                    tests_ever_ran = True
                    edits_since_last_test = False
                elif tc.name == "finish" and exec_result.ok:
                    finished_summary = str(tc.arguments.get("summary", "Fix completed."))
                    finished_tests_passed = bool(tc.arguments.get("tests_passed", False))

                # Loop breaker: detect identical consecutive tool calls
                sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True)}"
                if sig == last_signature:
                    repeat_count += 1
                    if repeat_count >= 2:
                        messages.append(
                            Message(
                                role="user",
                                content=(
                                    f"LOOP GUARDRAIL: You called `{tc.name}` with identical "
                                    "arguments multiple times. Try a different approach."
                                ),
                            )
                        )
                        repeat_count = 0
                else:
                    last_signature = sig
                    repeat_count = 0

            steps.append(step_record)
            if on_step:
                on_step(step_record)

            if finished_summary is not None:
                diff = await _capture_git_diff(self.repo_path)
                return SolveResult(
                    status="solved" if finished_tests_passed else "failed",
                    summary=finished_summary,
                    tests_passed=finished_tests_passed,
                    git_diff=diff,
                    sandbox_mode=self.sandbox.mode,
                    steps=steps,
                    total_tokens=total_tokens,
                    total_cost_usd=round(total_cost, 6),
                )

        diff = await _capture_git_diff(self.repo_path)
        return SolveResult(
            status="max_steps",
            summary=f"Reached maximum step limit ({self.max_steps}) without calling finish.",
            tests_passed=False,
            git_diff=diff,
            sandbox_mode=self.sandbox.mode,
            steps=steps,
            total_tokens=total_tokens,
            total_cost_usd=round(total_cost, 6),
        )
