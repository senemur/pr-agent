"""Unit tests for LLMRouter retry, failover, and cost/token accounting."""

import pytest
from pydantic import BaseModel

from pr_agent.llm import (
    LLMError,
    LLMProvider,
    LLMRateLimitError,
    LLMResponse,
    LLMRouter,
    LLMTransientError,
    Message,
    TokenUsage,
    ToolDefinition,
)
from pr_agent.llm.pricing import estimate_cost_usd


class _FakeProvider(LLMProvider):
    """Deterministic test double that returns responses or raises scripted errors."""

    def __init__(
        self,
        name: str,
        model: str,
        outcomes: list[LLMResponse | Exception],
    ) -> None:
        self.provider_name = name
        self.model = model
        self._outcomes = list(outcomes)
        self.call_count = 0

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.call_count += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_response(provider: str, model: str, text: str, cost: float = 0.001) -> LLMResponse:
    return LLMResponse(
        content=text,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            estimated_cost_usd=cost,
        ),
        model=model,
        provider=provider,
        latency_ms=42.0,
    )


async def test_router_retries_transient_then_succeeds() -> None:
    primary = _FakeProvider(
        "gemini",
        "gemini-2.5-flash",
        [
            LLMTransientError("503 overloaded", provider="gemini", status_code=503),
            _make_response("gemini", "gemini-2.5-flash", "recovered"),
        ],
    )
    router = LLMRouter(primary=primary, max_retries=2, retry_base_wait=0.01)

    res = await router.complete([Message(role="user", content="hi")])

    assert res.content == "recovered"
    assert primary.call_count == 2
    assert router.stats.primary_calls == 1
    assert router.stats.fallback_calls == 0
    assert router.stats.total_input_tokens == 100


async def test_router_falls_back_on_rate_limit() -> None:
    primary = _FakeProvider(
        "gemini",
        "gemini-2.5-flash",
        [
            LLMRateLimitError("429 quota", provider="gemini", status_code=429),
            LLMRateLimitError("429 quota", provider="gemini", status_code=429),
        ],
    )
    fallback = _FakeProvider(
        "fallback",
        "gpt-oss-120b",
        [_make_response("fallback", "gpt-oss-120b", "from-fallback", cost=0.0)],
    )
    router = LLMRouter(primary=primary, fallback=fallback, max_retries=1, retry_base_wait=0.01)

    res = await router.complete([Message(role="user", content="hi")])

    assert res.content == "from-fallback"
    assert res.provider == "fallback"
    assert primary.call_count == 2
    assert fallback.call_count == 1
    assert router.stats.primary_calls == 0
    assert router.stats.fallback_calls == 1


async def test_router_raises_when_no_fallback() -> None:
    primary = _FakeProvider(
        "gemini",
        "gemini-2.5-flash",
        [LLMError("bad request", provider="gemini", status_code=400)],
    )
    router = LLMRouter(primary=primary, fallback=None, max_retries=1, retry_base_wait=0.01)

    with pytest.raises(LLMError):
        await router.complete([Message(role="user", content="hi")])


async def test_router_use_fallback_only() -> None:
    primary = _FakeProvider("gemini", "gemini-2.5-flash", [])
    fallback = _FakeProvider(
        "fallback",
        "gpt-oss-120b",
        [_make_response("fallback", "gpt-oss-120b", "direct-fallback", cost=0.0)],
    )
    router = LLMRouter(primary=primary, fallback=fallback, max_retries=0)

    res = await router.complete([Message(role="user", content="hi")], use_fallback_only=True)

    assert res.content == "direct-fallback"
    assert primary.call_count == 0
    assert fallback.call_count == 1


def test_pricing_estimation() -> None:
    assert estimate_cost_usd("gemini-2.5-flash", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert estimate_cost_usd("gpt-oss-120b", 10_000, 5_000) == 0.0
