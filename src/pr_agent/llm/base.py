"""Abstract base interface for LLM providers."""

from abc import ABC, abstractmethod

from pydantic import BaseModel

from pr_agent.llm.types import LLMResponse, Message, ToolDefinition


class LLMProvider(ABC):
    """Common async contract implemented by every LLM backend."""

    provider_name: str
    model: str

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send messages to the model and return a normalized LLMResponse."""
