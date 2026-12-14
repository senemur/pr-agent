"""Pydantic-validated ToolRegistry for safe, provider-agnostic LLM tool calling."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from pr_agent.llm.types import ToolDefinition


def _clean_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip redundant Pydantic 'title' keys to keep tool schemas compact for LLMs."""
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if isinstance(value, dict):
            cleaned[key] = _clean_json_schema(value)
        elif isinstance(value, list):
            cleaned[key] = [
                _clean_json_schema(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned


class ToolExecutionResult(BaseModel):
    """Structured outcome returned to the agent loop after running a tool."""

    tool_name: str
    ok: bool
    output: str
    truncated: bool = False


@dataclass
class ToolSpec:
    """Registered tool metadata and async handler."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], Awaitable[str]]


class ToolRegistry:
    """Stores coding tools, exports JSON Schemas, and executes calls safely."""

    def __init__(self, *, max_output_chars: int = 8000) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.max_output_chars = max_output_chars

    def register(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[Any], Awaitable[str]],
    ) -> None:
        self._tools[name] = ToolSpec(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
        )

    def definitions(self) -> list[ToolDefinition]:
        """Export all registered tools in normalized ToolDefinition format."""
        return [
            ToolDefinition(
                name=spec.name,
                description=spec.description,
                parameters=_clean_json_schema(spec.args_model.model_json_schema()),
            )
            for spec in self._tools.values()
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        """Validate inputs, run the tool handler, and return bounded string output."""
        spec = self._tools.get(name)
        if spec is None:
            available = ", ".join(sorted(self._tools))
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"ERROR: Unknown tool '{name}'. Available tools: {available}",
            )

        try:
            validated_args = spec.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"ERROR: Invalid arguments for '{name}': {exc}",
            )

        try:
            raw_output = await spec.handler(validated_args)
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output=f"ERROR: Tool '{name}' failed: {exc}",
            )

        truncated = False
        if len(raw_output) > self.max_output_chars:
            truncated = True
            omitted = len(raw_output) - self.max_output_chars
            raw_output = (
                f"{raw_output[: self.max_output_chars]}\n"
                f"... [{omitted} chars truncated]"
            )

        return ToolExecutionResult(
            tool_name=name,
            ok=True,
            output=raw_output,
            truncated=truncated,
        )
