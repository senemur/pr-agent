"""Mini SWE-bench evaluation suite, hidden-grader runner, and benchmark reporting."""

from pr_agent.evals.runner import (
    EvalReport,
    EvalTaskResult,
    load_eval_report,
    render_comparison_markdown,
    render_markdown_report,
    run_eval_suite,
    run_single_eval_task,
    save_eval_report,
)
from pr_agent.evals.tasks import EVAL_TASKS, EvalTask, get_eval_tasks

__all__ = [
    "EVAL_TASKS",
    "EvalReport",
    "EvalTask",
    "EvalTaskResult",
    "get_eval_tasks",
    "load_eval_report",
    "render_comparison_markdown",
    "render_markdown_report",
    "run_eval_suite",
    "run_single_eval_task",
    "save_eval_report",
]
