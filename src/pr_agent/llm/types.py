"""Provider-agnostic data models and error hierarchy for LLM interactions."""

from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """A structured function/tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = Field(default=None, exclude=True)


class Message(BaseModel):
    """A single turn in a conversation, normalized across providers."""

    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class ToolDefinition(BaseModel):
    """JSON-Schema tool specification passed to an LLM."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class TokenUsage(BaseModel):
    """Token consumption and estimated USD cost for a single LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class LLMResponse(BaseModel):
    """Normalized response returned by any LLMProvider."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    parsed: Any | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str
    provider: str
    latency_ms: float = 0.0
    finish_reason: str | None = None

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class LLMError(Exception):
    """Base exception for LLM provider failures."""

    def __init__(self, message: str, *, provider: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


class LLMRateLimitError(LLMError):
    """Raised when a provider returns HTTP 429 / quota exhaustion."""


class LLMTransientError(LLMError):
    """Raised for retryable network, timeout, or 5xx server failures."""
