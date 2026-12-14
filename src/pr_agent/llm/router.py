"""Resilient LLM router with exponential backoff retries, fallback failover, and usage stats."""

import logging

from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from pr_agent.config import Settings
from pr_agent.llm.base import LLMProvider
from pr_agent.llm.gemini import GeminiProvider
from pr_agent.llm.openai_compat import OpenAICompatibleProvider
from pr_agent.llm.types import (
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMTransientError,
    Message,
    ToolDefinition,
)

logger = logging.getLogger(__name__)


class RouterStats(BaseModel):
    """Cumulative metrics tracked across an entire agent run."""

    total_calls: int = 0
    primary_calls: int = 0
    fallback_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0


class LLMRouter:
    """Executes LLM requests with retry + automatic fallback on rate limits or transient errors."""

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        *,
        max_retries: int = 2,
        retry_base_wait: float = 1.0,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.max_retries = max_retries
        self.retry_base_wait = retry_base_wait
        self.stats = RouterStats()

    async def _call_with_retry(
        self,
        provider: LLMProvider,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None,
        response_schema: type[BaseModel] | None,
        temperature: float,
        max_tokens: int | None,
    ) -> LLMResponse:
        retrying = AsyncRetrying(
            retry=retry_if_exception_type((LLMRateLimitError, LLMTransientError)),
            stop=stop_after_attempt(self.max_retries + 1),
            wait=wait_exponential_jitter(initial=self.retry_base_wait, max=8.0),
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                return await provider.complete(
                    messages,
                    tools=tools,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
        raise RuntimeError("Unreachable retry loop exit")

    def _record_usage(self, response: LLMResponse, *, used_fallback: bool) -> None:
        self.stats.total_calls += 1
        if used_fallback:
            self.stats.fallback_calls += 1
        else:
            self.stats.primary_calls += 1
        self.stats.total_input_tokens += response.usage.input_tokens
        self.stats.total_output_tokens += response.usage.output_tokens
        self.stats.total_cost_usd = round(
            self.stats.total_cost_usd + response.usage.estimated_cost_usd, 6
        )

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        use_fallback_only: bool = False,
    ) -> LLMResponse:
        """Complete a prompt using primary provider, failing over to fallback if needed."""
        if use_fallback_only:
            if self.fallback is None:
                raise LLMError("Fallback provider is not configured.", provider="router")
            response = await self._call_with_retry(
                self.fallback,
                messages,
                tools=tools,
                response_schema=response_schema,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self._record_usage(response, used_fallback=True)
            return response

        try:
            response = await self._call_with_retry(
                self.primary,
                messages,
                tools=tools,
                response_schema=response_schema,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self._record_usage(response, used_fallback=False)
            return response
        except (LLMRateLimitError, LLMTransientError, LLMError) as exc:
            if self.fallback is None:
                raise
            logger.warning(
                "Primary provider '%s' failed (%s). Failing over to '%s'.",
                self.primary.provider_name,
                exc,
                self.fallback.provider_name,
            )
            response = await self._call_with_retry(
                self.fallback,
                messages,
                tools=tools,
                response_schema=response_schema,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self._record_usage(response, used_fallback=True)
            return response


def create_llm_router(settings: Settings) -> LLMRouter:
    """Build an LLMRouter from application Settings."""
    fallback: LLMProvider | None = None
    if settings.has_fallback:
        fallback = OpenAICompatibleProvider(
            api_key=settings.fallback_api_key or "not-required",
            base_url=settings.fallback_base_url or "",
            model=settings.fallback_model or "",
            provider_name="fallback",
        )

    if settings.has_gemini:
        primary: LLMProvider = GeminiProvider(
            api_key=settings.gemini_api_key or "",
            model=settings.gemini_model,
        )
        return LLMRouter(primary=primary, fallback=fallback)

    if fallback is not None:
        return LLMRouter(primary=fallback, fallback=None)

    raise LLMError(
        "No LLM provider configured. Set GEMINI_API_KEY or FALLBACK_* in .env.",
        provider="router",
    )
