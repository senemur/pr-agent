"""Unit tests for path security, coding tools, ToolRegistry, and LocalSandbox."""

from pathlib import Path

import pytest

from pr_agent.sandbox import LocalSandbox
from pr_agent.tools import build_repo_tool_registry, resolve_safe_path


def test_resolve_safe_path_blocks_traversal_and_git(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    ok_path = resolve_safe_path(tmp_path, "src/app.py")
    assert ok_path == (tmp_path / "src" / "app.py").resolve()

    with pytest.raises(ValueError, match="escapes repository root"):
        resolve_safe_path(tmp_path, "../secret.txt")

    with pytest.raises(ValueError, match=".git"):
        resolve_safe_path(tmp_path, ".git/config")


async def test_repo_tools_end_to_end(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )
    sandbox = LocalSandbox(tmp_path)
    registry = build_repo_tool_registry(tmp_path, sandbox, default_test_command="python --version")

    # list_files
    listed = await registry.execute("list_files", {})
    assert listed.ok and "calc.py" in listed.output

    # search_code
    found = await registry.execute("search_code", {"query": "def add"})
    assert found.ok and "calc.py:1:" in found.output

    # read_file
    read = await registry.execute("read_file", {"path": "calc.py"})
    assert read.ok and "1 | def add(a, b):" in read.output

    # edit_file with non-matching old_text gives clean error feedback
    bad_edit = await registry.execute(
        "edit_file",
        {"path": "calc.py", "old_text": "nonexistent", "new_text": "x"},
    )
    assert "ERROR: old_text not found" in bad_edit.output

    # edit_file valid fix
    good_edit = await registry.execute(
        "edit_file",
        {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"},
    )
    assert good_edit.ok and "OK:" in good_edit.output
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")

    # unknown tool and bad args never crash the loop
    unknown = await registry.execute("drop_database", {})
    assert unknown.ok is False and "Unknown tool" in unknown.output

    invalid_args = await registry.execute("read_file", {"start_line": -5})
    assert invalid_args.ok is False and "Invalid arguments" in invalid_args.output

    # run_tests via LocalSandbox
    test_res = await registry.execute("run_tests", {})
    assert test_res.ok and "exit_code: 0" in test_res.output
