"""Centralized application settings loaded from environment variables / .env."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for PR Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary LLM: Google Gemini
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # Fallback LLM: Any OpenAI-compatible API (Groq, OpenRouter, GitHub Models, Ollama)
    fallback_api_key: str | None = Field(default=None, alias="FALLBACK_API_KEY")
    fallback_base_url: str | None = Field(default=None, alias="FALLBACK_BASE_URL")
    fallback_model: str | None = Field(default=None, alias="FALLBACK_MODEL")

    # GitHub API & Webhooks
    github_token: str | None = Field(default=None, alias="GITHUB_TOKEN")
    github_webhook_secret: str | None = Field(default=None, alias="GITHUB_WEBHOOK_SECRET")

    # Guardrails & Observability
    max_agent_steps: int = Field(default=15, ge=1, le=100, alias="MAX_AGENT_STEPS")
    trace_dir: Path = Field(default=Path("traces"), alias="TRACE_DIR")

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_fallback(self) -> bool:
        return bool(self.fallback_base_url and self.fallback_model)


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
