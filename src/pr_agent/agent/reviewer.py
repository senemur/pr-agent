"""Structured Pull Request Reviewer with deterministic line-grounding guardrails."""

from typing import Literal

from pydantic import BaseModel, Field

from pr_agent.github import (
    GitHubClient,
    PreparedPRContext,
    PullRequest,
    ReviewCommentPayload,
    parse_pr_url,
    prepare_pr_context,
)
from pr_agent.llm import LLMResponse, LLMRouter, Message

Severity = Literal["critical", "warning", "suggestion"]
Category = Literal["bug", "security", "performance", "maintainability", "tests"]
RiskLevel = Literal["low", "medium", "high"]

_SYSTEM_PROMPT = """\
You are a senior software engineer performing a focused, high-signal Pull Request code review.

Rules:
1. Focus on real defects: bugs, edge cases, security vulnerabilities, race conditions,
   resource leaks, broken error handling, and missing tests for risky logic.
2. Avoid nitpicking formatting or style unless it causes real confusion or bugs.
3. Each diff line is prefixed with its exact new-file line number like `   42 | +code`.
   When reporting a finding, cite the exact file path and line number shown on the left.
   Only cite line numbers that actually appear in the diff; otherwise set `line` to null.
4. Keep explanations concise, concrete, and actionable with a specific fix suggestion.
5. If the PR looks clean and safe, return an empty `findings` list and `risk_level: "low"`.
"""


class ReviewFinding(BaseModel):
    """A single actionable finding discovered in a Pull Request."""

    file: str = Field(description="Exact relative path of the file from the diff header.")
    line: int | None = Field(
        default=None,
        description="Exact new-file line number from the annotated diff, or null if file-level.",
    )
    severity: Severity
    category: Category
    title: str = Field(description="Short 4-10 word summary of the issue.")
    explanation: str = Field(description="Clear explanation of why this is a problem.")
    suggestion: str | None = Field(
        default=None,
        description="Concrete fix or improved code snippet.",
    )


class PRReviewReport(BaseModel):
    """Structured review output produced by the LLM."""

    summary: str = Field(description="Concise 2-3 sentence summary of what the PR changes.")
    risk_level: RiskLevel = Field(description="Overall merge risk: low, medium, or high.")
    findings: list[ReviewFinding] = Field(default_factory=list)
    praise: list[str] = Field(
        default_factory=list,
        description="Up to 2 brief notes on well-implemented parts of the PR.",
    )


class ReviewRunResult(BaseModel):
    """Complete output of a PR review run, including grounded comments and metrics."""

    pr: PullRequest
    report: PRReviewReport
    context: PreparedPRContext
    llm_response: LLMResponse
    inline_comments: list[ReviewCommentPayload] = Field(default_factory=list)
    general_findings: list[ReviewFinding] = Field(default_factory=list)
    posted_review_url: str | None = None


def build_review_prompt(pr: PullRequest, context: PreparedPRContext) -> str:
    """Assemble the user prompt containing PR metadata and line-annotated diffs."""
    skipped_note = (
        "\n".join(f"- {item}" for item in context.skipped_files)
        if context.skipped_files
        else "None"
    )
    pr_body = pr.body.strip() or "(No description provided.)"
    if len(pr_body) > 2000:
        pr_body = pr_body[:2000] + "\n... [PR description truncated]"

    return (
        f"## Pull Request Metadata\n"
        f"- **PR:** {pr.ref.full_name}\n"
        f"- **Title:** {pr.title}\n"
        f"- **Author:** {pr.author}\n"
        f"- **Branches:** `{pr.head_branch}` -> `{pr.base_branch}`\n\n"
        f"### Description\n{pr_body}\n\n"
        f"### Skipped Files\n{skipped_note}\n\n"
        f"## Annotated Diffs\n{context.rendered_diff}"
    )


def _format_inline_comment(finding: ReviewFinding) -> str:
    badge = {"critical": "CRITICAL", "warning": "WARNING", "suggestion": "SUGGESTION"}[
        finding.severity
    ]
    parts = [f"**[{badge} | {finding.category}] {finding.title}**", "", finding.explanation]
    if finding.suggestion:
        parts.extend(["", f"**Suggestion:** {finding.suggestion}"])
    return "\n".join(parts)


def ground_findings(
    report: PRReviewReport, context: PreparedPRContext
) -> tuple[list[ReviewCommentPayload], list[ReviewFinding]]:
    """Deterministically split findings into valid inline comments vs. summary-level notes.

    This guardrail prevents GitHub API 422 errors when an LLM cites a line number
    outside the visible diff hunk or references an omitted file.
    """
    inline_comments: list[ReviewCommentPayload] = []
    general_findings: list[ReviewFinding] = []

    for finding in report.findings:
        valid_lines = context.valid_lines_by_file.get(finding.file)
        if valid_lines and finding.line is not None and finding.line in valid_lines:
            inline_comments.append(
                ReviewCommentPayload(
                    path=finding.file,
                    line=finding.line,
                    body=_format_inline_comment(finding),
                    side="RIGHT",
                )
            )
        else:
            general_findings.append(finding)

    return inline_comments, general_findings


def format_github_summary_body(
    report: PRReviewReport,
    general_findings: list[ReviewFinding],
    context: PreparedPRContext,
) -> str:
    """Render the top-level GitHub review comment body in clean Markdown."""
    lines = [
        f"## Automated PR Review (Risk: `{report.risk_level.upper()}`)",
        "",
        report.summary,
    ]

    if report.praise:
        lines.extend(["", "### What Looks Good"])
        lines.extend(f"- {item}" for item in report.praise)

    if general_findings:
        lines.extend(["", "### Additional Findings"])
        for finding in general_findings:
            loc = f"`{finding.file}:{finding.line}`" if finding.line else f"`{finding.file}`"
            lines.append(
                f"- **[{finding.severity.upper()} | {finding.category}]** {loc} — "
                f"**{finding.title}**: {finding.explanation}"
            )
            if finding.suggestion:
                lines.append(f"  - *Suggestion:* {finding.suggestion}")

    if context.skipped_files:
        lines.extend(["", "<details><summary>Skipped files</summary>", ""])
        lines.extend(f"- `{item}`" for item in context.skipped_files)
        lines.append("</details>")

    lines.extend(["", "*Reviewed by `pr-agent`.*"])
    return "\n".join(lines)


class PRReviewer:
    """Orchestrates deterministic PR fetching/diffing with LLM structured review."""

    def __init__(self, llm: LLMRouter, github: GitHubClient) -> None:
        self.llm = llm
        self.github = github

    async def review_pr(
        self,
        pr_url: str,
        *,
        post_to_github: bool = False,
        use_fallback_only: bool = False,
    ) -> ReviewRunResult:
        """Fetch, analyze, ground, and optionally post a review for a GitHub PR."""
        ref = parse_pr_url(pr_url)
        pr = await self.github.get_pull_request(ref)
        context = prepare_pr_context(pr)

        if not context.included_files:
            empty_report = PRReviewReport(
                summary=(
                    "No reviewable text diffs were found in this PR "
                    "(only binary or lockfiles)."
                ),
                risk_level="low",
                findings=[],
            )
            empty_response = LLMResponse(
                content=None,
                parsed=empty_report,
                model="none",
                provider="deterministic",
            )
            return ReviewRunResult(
                pr=pr,
                report=empty_report,
                context=context,
                llm_response=empty_response,
            )

        user_prompt = build_review_prompt(pr, context)
        llm_response = await self.llm.complete(
            [
                Message(role="system", content=_SYSTEM_PROMPT),
                Message(role="user", content=user_prompt),
            ],
            response_schema=PRReviewReport,
            temperature=0.0,
            use_fallback_only=use_fallback_only,
        )
        report: PRReviewReport = llm_response.parsed
        inline_comments, general_findings = ground_findings(report, context)

        posted_url: str | None = None
        if post_to_github:
            summary_body = format_github_summary_body(report, general_findings, context)
            posted_url = await self.github.post_pull_request_review(
                ref,
                head_sha=pr.head_sha,
                body=summary_body,
                comments=inline_comments,
                event="COMMENT",
            )

        return ReviewRunResult(
            pr=pr,
            report=report,
            context=context,
            llm_response=llm_response,
            inline_comments=inline_comments,
            general_findings=general_findings,
            posted_review_url=posted_url,
        )
