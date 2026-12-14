"""GitHub REST API client, models, and diff annotation utilities."""

from pr_agent.github.client import GitHubAPIError, GitHubClient
from pr_agent.github.diff import (
    PreparedPRContext,
    annotate_patch_with_line_numbers,
    prepare_pr_context,
    should_skip_file,
)
from pr_agent.github.models import (
    GitHubIssue,
    IssueReference,
    PRFile,
    PRReference,
    PullRequest,
    ReviewCommentPayload,
    parse_issue_url,
    parse_pr_url,
)

__all__ = [
    "GitHubAPIError",
    "GitHubClient",
    "GitHubIssue",
    "IssueReference",
    "PRFile",
    "PRReference",
    "PreparedPRContext",
    "PullRequest",
    "ReviewCommentPayload",
    "annotate_patch_with_line_numbers",
    "parse_issue_url",
    "parse_pr_url",
    "prepare_pr_context",
    "should_skip_file",
]
