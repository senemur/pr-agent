"""OpenAI-compatible LLM provider (Cerebras, Groq, OpenRouter, GitHub Models, Ollama)."""

import json
import re
import time
from typing import Any

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from pr_agent.llm.base import LLMProvider
from pr_agent.llm.pricing import estimate_cost_usd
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

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_json_fences(raw: str) -> str:
    return _JSON_FENCE_RE.sub("", raw.strip())


class OpenAICompatibleProvider(LLMProvider):
    """Async provider for any OpenAI Chat Completions compatible endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        provider_name: str = "openai_compat",
    ) -> None:
        self.model = model
        self.provider_name = provider_name
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    def _build_messages(
        self,
        messages: list[Message],
        response_schema: type[BaseModel] | None,
    ) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []

        if response_schema is not None:
            schema_json = json.dumps(response_schema.model_json_schema(), ensure_ascii=False)
            payload.append(
                {
                    "role": "system",
                    "content": (
                        "You MUST respond with a single valid JSON object matching this JSON "
                        f"Schema. Do not include markdown fences or extra text.\n{schema_json}"
                    ),
                }
            )

        for msg in messages:
            if msg.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.content}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                payload.append(entry)
            elif msg.role == "tool":
                payload.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "content": msg.content or "",
                    }
                )
            else:
                payload.append({"role": msg.role, "content": msg.content or ""})

        return payload

    def _build_tools(
        self, tools: list[ToolDefinition] | None
    ) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(messages, response_schema),
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        openai_tools = self._build_tools(tools)
        if openai_tools:
            kwargs["tools"] = openai_tools

        if response_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        try:
            raw_response = await self._client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            raise LLMRateLimitError(
                str(exc), provider=self.provider_name, status_code=429
            ) from exc
        except (
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ) as exc:
            raise LLMTransientError(
                str(exc),
                provider=self.provider_name,
                status_code=getattr(exc, "status_code", None),
            ) from exc
        except openai.APIStatusError as exc:
            if exc.status_code == 429:
                raise LLMRateLimitError(
                    str(exc), provider=self.provider_name, status_code=429
                ) from exc
            if exc.status_code >= 500:
                raise LLMTransientError(
                    str(exc), provider=self.provider_name, status_code=exc.status_code
                ) from exc
            raise LLMError(
                str(exc), provider=self.provider_name, status_code=exc.status_code
            ) from exc
        except Exception as exc:
            raise LLMError(str(exc), provider=self.provider_name) from exc

        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        choice = raw_response.choices[0]
        message = choice.message
        content = message.content

        tool_calls: list[ToolCall] = []
        if message.tool_calls:
            for tc in message.tool_calls:
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {"_raw": raw_args}
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=parsed_args if isinstance(parsed_args, dict) else {},
                    )
                )

        parsed = None
        if response_schema is not None and content:
            try:
                parsed = response_schema.model_validate_json(_strip_json_fences(content))
            except ValidationError as exc:
                raise LLMError(
                    f"Structured output validation failed: {exc}",
                    provider=self.provider_name,
                ) from exc

        raw_usage = raw_response.usage
        input_tokens = (raw_usage.prompt_tokens or 0) if raw_usage else 0
        output_tokens = (raw_usage.completion_tokens or 0) if raw_usage else 0
        total_tokens = (
            (raw_usage.total_tokens or (input_tokens + output_tokens))
            if raw_usage
            else 0
        )

        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimate_cost_usd(self.model, input_tokens, output_tokens),
        )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            parsed=parsed,
            usage=usage,
            model=self.model,
            provider=self.provider_name,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason,
        )
