"""Unit tests for IssueSolverAgent loop, verification gate, and guardrails."""

from pathlib import Path

from pydantic import BaseModel

from pr_agent.agent import IssueSolverAgent
from pr_agent.llm import (
    LLMProvider,
    LLMResponse,
    LLMRouter,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from pr_agent.sandbox import LocalSandbox


class _ScriptedProvider(LLMProvider):
    provider_name = "scripted"
    model = "mock-1"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.received_messages: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.received_messages.append(list(messages))
        return self._responses.pop(0)


def _tool_resp(name: str, args: dict, *, cost: float = 0.001) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=args)],
        usage=TokenUsage(
            input_tokens=50,
            output_tokens=20,
            total_tokens=70,
            estimated_cost_usd=cost,
        ),
        model="mock-1",
        provider="scripted",
        latency_ms=10.0,
    )


async def test_solver_verification_gate_and_solve(tmp_path: Path) -> None:
    (tmp_path / "math_ops.py").write_text("def sub(a, b):\n    return a + b\n", encoding="utf-8")

    # Script: edit -> premature finish (blocked by verification gate!) -> run_tests -> finish
    provider = _ScriptedProvider(
        [
            _tool_resp(
                "edit_file",
                {"path": "math_ops.py", "old_text": "return a + b", "new_text": "return a - b"},
            ),
            _tool_resp("finish", {"summary": "Fixed subtraction.", "tests_passed": True}),
            _tool_resp("run_tests", {"command": 'python -c "assert 5 - 2 == 3"'}),
            _tool_resp(
                "finish",
                {"summary": "Fixed subtraction and verified.", "tests_passed": True},
            ),
        ]
    )
    router = LLMRouter(primary=provider, max_retries=0)
    agent = IssueSolverAgent(
        llm=router,
        repo_path=tmp_path,
        sandbox=LocalSandbox(tmp_path),
        max_steps=6,
    )

    result = await agent.solve("sub() adds instead of subtracting.")

    assert result.status == "solved"
    assert result.tests_passed is True
    assert len(result.steps) == 4
    # Step 2's premature finish must have been rejected by the verification gate
    assert result.steps[1].tool_calls[0].ok is False
    assert "VERIFICATION GATE" in result.steps[1].tool_calls[0].output_preview
    assert "return a - b" in (tmp_path / "math_ops.py").read_text(encoding="utf-8")


async def test_solver_respects_max_steps(tmp_path: Path) -> None:
    provider = _ScriptedProvider(
        [
            _tool_resp("list_files", {}),
            _tool_resp("list_files", {}),
        ]
    )
    router = LLMRouter(primary=provider, max_retries=0)
    agent = IssueSolverAgent(
        llm=router,
        repo_path=tmp_path,
        sandbox=LocalSandbox(tmp_path),
        max_steps=2,
    )

    result = await agent.solve("Endless task")
    assert result.status == "max_steps"
    assert len(result.steps) == 2


async def test_solver_respects_cost_budget(tmp_path: Path) -> None:
    provider = _ScriptedProvider(
        [
            _tool_resp("list_files", {}, cost=0.10),
            _tool_resp("list_files", {}, cost=0.10),
        ]
    )
    router = LLMRouter(primary=provider, max_retries=0)
    agent = IssueSolverAgent(
        llm=router,
        repo_path=tmp_path,
        sandbox=LocalSandbox(tmp_path),
        max_steps=5,
        max_cost_usd=0.05,
    )

    result = await agent.solve("Expensive task")
    assert result.status == "budget_exceeded"
    assert len(result.steps) == 1
