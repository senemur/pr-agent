"""GitHub Webhook HMAC-SHA256 verification and trigger event parsing."""

import hashlib
import hmac
import re
from typing import Any

_TRIGGER_REVIEW_RE = re.compile(r"@pr-agent\s+review\b", re.IGNORECASE)


def verify_github_signature(
    payload_body: bytes,
    signature_header: str | None,
    secret: str,
) -> bool:
    """Verify GitHub's X-Hub-Signature-256 header using constant-time HMAC comparison."""
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        payload_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, signature_header)


def extract_webhook_action(
    event_type: str,
    payload: dict[str, Any],
) -> dict[str, str] | None:
    """Extract an actionable agent command from a GitHub webhook event payload."""
    action = payload.get("action", "")

    if event_type == "pull_request" and action in {"opened", "reopened"}:
        pr = payload.get("pull_request") or {}
        html_url = pr.get("html_url")
        if isinstance(html_url, str) and html_url:
            return {"action": "review", "pr_url": html_url, "trigger": f"pull_request.{action}"}

    if event_type == "issue_comment" and action == "created":
        issue = payload.get("issue") or {}
        comment = payload.get("comment") or {}
        body = comment.get("body") or ""
        # Only trigger PR review if the comment is on a Pull Request
        if "pull_request" in issue and _TRIGGER_REVIEW_RE.search(body):
            html_url = issue.get("html_url")
            if isinstance(html_url, str) and html_url:
                return {
                    "action": "review",
                    "pr_url": html_url,
                    "trigger": "issue_comment.@pr-agent",
                }

    return None
