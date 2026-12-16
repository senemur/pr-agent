"""GitHub REST API client, models, diff annotation, and safe Git operations."""

from pr_agent.github.client import GitHubAPIError, GitHubClient
from pr_agent.github.diff import (
    PreparedPRContext,
    annotate_patch_with_line_numbers,
    prepare_pr_context,
    should_skip_file,
)
from pr_agent.github.git_ops import (
    GitOperationError,
    clone_repo,
    commit_and_push,
    create_branch,
    get_current_branch,
    has_changes,
    list_changed_files,
    make_issue_branch_name,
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
    "GitOperationError",
    "IssueReference",
    "PRFile",
    "PRReference",
    "PreparedPRContext",
    "PullRequest",
    "ReviewCommentPayload",
    "annotate_patch_with_line_numbers",
    "clone_repo",
    "commit_and_push",
    "create_branch",
    "get_current_branch",
    "has_changes",
    "list_changed_files",
    "make_issue_branch_name",
    "parse_issue_url",
    "parse_pr_url",
    "prepare_pr_context",
    "should_skip_file",
]
