"""Google Gemini LLM provider built on the official google-genai SDK."""

import base64
import re
import time
import uuid

from google import genai
from google.genai import errors, types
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


class GeminiProvider(LLMProvider):
    """Async provider wrapping Google Gemini via google-genai."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.model = model
        self._client = genai.Client(api_key=api_key)

    def _build_contents(
        self, messages: list[Message]
    ) -> tuple[str | None, list[types.Content]]:
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue

            if msg.role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg.content or "")],
                    )
                )
            elif msg.role == "assistant":
                parts: list[types.Part] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    sig_bytes = (
                        base64.b64decode(tc.thought_signature)
                        if tc.thought_signature
                        else None
                    )
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                name=tc.name,
                                args=tc.arguments,
                            ),
                            thought_signature=sig_bytes,
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg.name or "tool",
                                response={"result": msg.content or ""},
                            )
                        ],
                    )
                )

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    def _build_tools(self, tools: list[ToolDefinition] | None) -> list[types.Tool] | None:
        if not tools:
            return None
        declarations = [
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.parameters,
            )
            for tool in tools
        ]
        return [types.Tool(function_declarations=declarations)]

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        system_instruction, contents = self._build_contents(messages)
        gemini_tools = self._build_tools(tools)

        config_kwargs: dict = {
            "temperature": temperature,
            "system_instruction": system_instruction,
            "tools": gemini_tools,
        }
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs)

        start = time.perf_counter()
        try:
            raw_response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except errors.APIError as exc:
            status = getattr(exc, "code", None)
            if status == 429:
                raise LLMRateLimitError(
                    str(exc), provider=self.provider_name, status_code=429
                ) from exc
            if status in {500, 502, 503, 504}:
                raise LLMTransientError(
                    str(exc), provider=self.provider_name, status_code=status
                ) from exc
            raise LLMError(
                str(exc), provider=self.provider_name, status_code=status
            ) from exc
        except (TimeoutError, ConnectionError) as exc:
            raise LLMTransientError(str(exc), provider=self.provider_name) from exc
        except Exception as exc:
            raise LLMError(str(exc), provider=self.provider_name) from exc

        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None

        candidates = raw_response.candidates or []
        if candidates:
            candidate = candidates[0]
            if candidate.finish_reason is not None:
                finish_reason = str(candidate.finish_reason)
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if part.text:
                        text_chunks.append(part.text)
                    if part.function_call:
                        fc = part.function_call
                        raw_sig = getattr(part, "thought_signature", None)
                        encoded_sig = (
                            base64.b64encode(raw_sig).decode("ascii")
                            if isinstance(raw_sig, (bytes, bytearray))
                            else None
                        )
                        tool_calls.append(
                            ToolCall(
                                id=getattr(fc, "id", None) or f"call_{uuid.uuid4().hex[:12]}",
                                name=fc.name or "",
                                arguments=dict(fc.args) if fc.args else {},
                                thought_signature=encoded_sig,
                            )
                        )

        content = "".join(text_chunks) if text_chunks else None
        parsed = None
        if response_schema is not None and content:
            try:
                parsed = response_schema.model_validate_json(_strip_json_fences(content))
            except ValidationError as exc:
                raise LLMError(
                    f"Structured output validation failed: {exc}",
                    provider=self.provider_name,
                ) from exc

        usage_meta = raw_response.usage_metadata
        input_tokens = (getattr(usage_meta, "prompt_token_count", None) or 0) if usage_meta else 0
        output_tokens = (
            (getattr(usage_meta, "candidates_token_count", None) or 0) if usage_meta else 0
        )
        total_tokens = (
            (getattr(usage_meta, "total_token_count", None) or (input_tokens + output_tokens))
            if usage_meta
            else input_tokens + output_tokens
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
            finish_reason=finish_reason,
        )
