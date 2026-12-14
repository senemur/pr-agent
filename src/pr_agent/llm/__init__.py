"""LLM provider abstraction, retries, fallback routing, and token tracking."""

from pr_agent.llm.base import LLMProvider
from pr_agent.llm.gemini import GeminiProvider
from pr_agent.llm.openai_compat import OpenAICompatibleProvider
from pr_agent.llm.router import LLMRouter, RouterStats, create_llm_router
from pr_agent.llm.types import (
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMTransientError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

__all__ = [
    "GeminiProvider",
    "LLMError",
    "LLMProvider",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMRouter",
    "LLMTransientError",
    "Message",
    "OpenAICompatibleProvider",
    "RouterStats",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "create_llm_router",
]
