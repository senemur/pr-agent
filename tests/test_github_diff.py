"""Unit tests for PR URL parsing, diff line annotation, and context budgeting."""

import pytest

from pr_agent.github import (
    PRFile,
    PRReference,
    PullRequest,
    annotate_patch_with_line_numbers,
    parse_pr_url,
    prepare_pr_context,
)


def test_parse_pr_url_variants() -> None:
    ref1 = parse_pr_url("https://github.com/senemur/pr-agent/pull/42")
    assert ref1 == PRReference(owner="senemur", repo="pr-agent", number=42)

    ref2 = parse_pr_url("https://github.com/senemur/pr-agent/pull/7/files")
    assert ref2 == PRReference(owner="senemur", repo="pr-agent", number=7)

    ref3 = parse_pr_url("senemur/pr-agent#99")
    assert ref3 == PRReference(owner="senemur", repo="pr-agent", number=99)

    with pytest.raises(ValueError):
        parse_pr_url("https://github.com/senemur/pr-agent/issues/5")


def test_annotate_patch_with_line_numbers() -> None:
    patch = "\n".join(
        [
            "@@ -10,4 +10,5 @@ def divide(a, b):",
            " def divide(a, b):",
            "-    return a / b",
            "+    if b == 0:",
            "+        raise ValueError('zero')",
            "+    return a / b",
            " # end",
        ]
    )
    annotated, valid_lines, truncated = annotate_patch_with_line_numbers(patch)

    assert truncated is False
    # New file lines: 10 (context), 11 (+), 12 (+), 13 (+), 14 (context)
    assert valid_lines == {10, 11, 12, 13, 14}
    assert "   11 | +    if b == 0:" in annotated
    assert "      | -    return a / b" in annotated


def test_prepare_pr_context_skips_noise_and_respects_budget() -> None:
    pr = PullRequest(
        ref=PRReference(owner="acme", repo="demo", number=1),
        title="Demo PR",
        base_branch="main",
        head_branch="feat/demo",
        head_sha="abc123",
        html_url="https://github.com/acme/demo/pull/1",
        files=[
            PRFile(filename="uv.lock", status="modified", patch="@@ -1,1 +1,1 @@\n+x"),
            PRFile(filename="logo.png", status="added", patch=None),
            PRFile(
                filename="src/app.py",
                status="modified",
                additions=1,
                deletions=0,
                patch="@@ -1,1 +1,2 @@\n x = 1\n+y = 2",
            ),
            PRFile(
                filename="src/huge.py",
                status="modified",
                additions=100,
                deletions=0,
                patch="@@ -1,1 +1,2 @@\n " + ("a" * 500),
            ),
        ],
    )

    ctx = prepare_pr_context(pr, max_total_chars=250)

    assert ctx.included_files == ["src/app.py"]
    assert any("uv.lock (lockfile)" in s for s in ctx.skipped_files)
    assert any("logo.png (binary/generated asset)" in s for s in ctx.skipped_files)
    assert any("src/huge.py (context budget exceeded)" in s for s in ctx.skipped_files)
    assert ctx.valid_lines_by_file["src/app.py"] == {1, 2}
