"""Smoke tests verifying project setup, configuration, and CLI."""

from typer.testing import CliRunner

from pr_agent.cli import app
from pr_agent.config import Settings

runner = CliRunner()


def test_settings_defaults(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("FALLBACK_BASE_URL", raising=False)
    monkeypatch.delenv("FALLBACK_MODEL", raising=False)

    settings = Settings(_env_file=None)
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.max_agent_steps == 15
    assert settings.has_gemini is False
    assert settings.has_fallback is False


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "pr-agent v0.1.0" in result.stdout


def test_cli_doctor() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "PR Agent Environment Check" in result.stdout
