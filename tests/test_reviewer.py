"""Unit tests for PRReviewer orchestration and deterministic grounding guardrails."""

from unittest.mock import AsyncMock

from pr_agent.agent.reviewer import (
    PRReviewer,
    PRReviewReport,
    ReviewFinding,
    ground_findings,
)
from pr_agent.github import PRFile, PRReference, PullRequest, prepare_pr_context
from pr_agent.llm import LLMResponse, TokenUsage


def _sample_pr() -> PullRequest:
    return PullRequest(
        ref=PRReference(owner="acme", repo="demo", number=5),
        title="Add divide helper",
        body="Adds division helper",
        author="dev",
        base_branch="main",
        head_branch="feat/divide",
        head_sha="deadbeef",
        html_url="https://github.com/acme/demo/pull/5",
        files=[
            PRFile(
                filename="src/math_utils.py",
                status="added",
                additions=2,
                deletions=0,
                patch="@@ -0,0 +1,2 @@\n+def divide(a, b):\n+    return a / b",
            )
        ],
    )


def test_ground_findings_separates_valid_inline_and_out_of_range() -> None:
    pr = _sample_pr()
    context = prepare_pr_context(pr)
    report = PRReviewReport(
        summary="Adds divide function without zero check.",
        risk_level="medium",
        findings=[
            ReviewFinding(
                file="src/math_utils.py",
                line=2,
                severity="critical",
                category="bug",
                title="Potential ZeroDivisionError",
                explanation="b may be 0.",
                suggestion="Guard against b == 0.",
            ),
            ReviewFinding(
                file="src/math_utils.py",
                line=999,  # Hallucinated line outside diff hunk!
                severity="warning",
                category="tests",
                title="Missing unit tests",
                explanation="No test file added.",
            ),
        ],
    )

    inline, general = ground_findings(report, context)

    assert len(inline) == 1
    assert inline[0].path == "src/math_utils.py"
    assert inline[0].line == 2
    assert "Potential ZeroDivisionError" in inline[0].body

    assert len(general) == 1
    assert general[0].title == "Missing unit tests"


async def test_reviewer_end_to_end_and_optional_post() -> None:
    pr = _sample_pr()
    report = PRReviewReport(
        summary="Division lacks zero guard.",
        risk_level="medium",
        findings=[
            ReviewFinding(
                file="src/math_utils.py",
                line=2,
                severity="critical",
                category="bug",
                title="Unhandled division by zero",
                explanation="Raises ZeroDivisionError when b == 0.",
            )
        ],
    )

    fake_llm = AsyncMock()
    fake_llm.complete.return_value = LLMResponse(
        content=report.model_dump_json(),
        parsed=report,
        usage=TokenUsage(input_tokens=200, output_tokens=80, total_tokens=280),
        model="gemini-2.5-flash",
        provider="gemini",
        latency_ms=310.0,
    )

    fake_github = AsyncMock()
    fake_github.get_pull_request.return_value = pr
    fake_github.post_pull_request_review.return_value = (
        "https://github.com/acme/demo/pull/5#pullrequestreview-1"
    )

    reviewer = PRReviewer(llm=fake_llm, github=fake_github)
    result = await reviewer.review_pr("acme/demo#5", post_to_github=True)

    assert result.report.risk_level == "medium"
    assert len(result.inline_comments) == 1
    assert result.posted_review_url == "https://github.com/acme/demo/pull/5#pullrequestreview-1"
    fake_github.post_pull_request_review.assert_awaited_once()


async def test_reviewer_skips_llm_for_lockfile_only_pr() -> None:
    pr = _sample_pr()
    pr.files = [PRFile(filename="uv.lock", status="modified", patch="@@ -1 +1 @@\n+x")]

    fake_llm = AsyncMock()
    fake_github = AsyncMock()
    fake_github.get_pull_request.return_value = pr

    reviewer = PRReviewer(llm=fake_llm, github=fake_github)
    result = await reviewer.review_pr("acme/demo#5", post_to_github=False)

    assert result.llm_response.provider == "deterministic"
    fake_llm.complete.assert_not_awaited()
