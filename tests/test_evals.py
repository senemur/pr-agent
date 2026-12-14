"""Unit tests for the Mini SWE-bench task suite and anti-tampering hidden grader."""

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from pr_agent.evals import (
    EVAL_TASKS,
    get_eval_tasks,
    load_eval_report,
    render_comparison_markdown,
    run_eval_suite,
    save_eval_report,
)
from pr_agent.llm import (
    LLMProvider,
    LLMResponse,
    LLMRouter,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


class _ScriptedEvalProvider(LLMProvider):
    provider_name = "scripted"
    model = "mock-eval"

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


def _tc_resp(name: str, args: dict) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCall(id=f"c_{name}", name=name, arguments=args)],
        usage=TokenUsage(
            input_tokens=40,
            output_tokens=20,
            total_tokens=60,
            estimated_cost_usd=0.0,
        ),
        model="mock-eval",
        provider="scripted",
        latency_ms=5.0,
    )


def test_eval_suite_has_10_unique_tasks() -> None:
    assert len(EVAL_TASKS) == 10
    ids = [t.id for t in EVAL_TASKS]
    assert len(ids) == len(set(ids))
    with pytest.raises(ValueError, match="Unknown eval task"):
        get_eval_tasks(["does_not_exist"])


@pytest.mark.parametrize("task", EVAL_TASKS, ids=[t.id for t in EVAL_TASKS])
def test_every_buggy_task_fails_its_hidden_grader_initially(tmp_path: Path, task) -> None:
    """Guarantees none of the 10 benchmark tasks pass trivially before a fix."""
    for rel_path, content in task.repo_files.items():
        p = tmp_path / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    hidden = tmp_path / "_hidden_eval_test.py"
    hidden.write_text(task.hidden_tests, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(hidden)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, f"Task {task.id} passed hidden tests without any fix!"


async def test_hidden_grader_catches_false_positive_agent(tmp_path: Path) -> None:
    """An agent that relies only on starter tests without fixing edge cases is flagged FP."""
    task = get_eval_tasks(["01_discount_bounds"])[0]
    provider = _ScriptedEvalProvider(
        [
            _tc_resp("run_tests", {"command": f"{sys.executable} -m pytest -q test_pricing.py"}),
            _tc_resp("finish", {"summary": "Starter tests already pass!", "tests_passed": True}),
        ]
    )
    router = LLMRouter(primary=provider, max_retries=0)
    report = await run_eval_suite(
        [task],
        router,
        label="cheater",
        sandbox_mode="local",
        max_steps=4,
    )

    assert report.passed_count == 0
    assert report.false_positive_count == 1
    assert report.results[0].passed is False
    assert report.results[0].false_positive is True


async def test_hidden_grader_passes_valid_fix_and_persists_report(tmp_path: Path) -> None:
    task = get_eval_tasks(["01_discount_bounds"])[0]
    provider = _ScriptedEvalProvider(
        [
            _tc_resp(
                "edit_file",
                {
                    "path": "pricing.py",
                    "old_text": "    return round(price - (price * percent / 100.0), 2)",
                    "new_text": (
                        "    if not (0 <= percent <= 100):\n"
                        '        raise ValueError("percent must be in [0, 100]")\n'
                        "    return round(price - (price * percent / 100.0), 2)"
                    ),
                },
            ),
            _tc_resp("run_tests", {"command": f"{sys.executable} -m pytest -q test_pricing.py"}),
            _tc_resp("finish", {"summary": "Validated percent bounds.", "tests_passed": True}),
        ]
    )
    router = LLMRouter(primary=provider, max_retries=0)
    report = await run_eval_suite(
        [task],
        router,
        label="valid-fix",
        sandbox_mode="local",
        max_steps=5,
    )

    assert report.passed_count == 1
    assert report.pass_at_1_pct == 100.0
    assert report.false_positive_count == 0

    json_path, md_path = save_eval_report(report, tmp_path / "out")
    reloaded = load_eval_report(json_path)
    assert reloaded.passed_count == 1
    assert "valid-fix" in md_path.read_text(encoding="utf-8")
    comparison = render_comparison_markdown([reloaded])
    assert "Model Benchmark Comparison" in comparison
