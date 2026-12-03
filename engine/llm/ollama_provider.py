"""Ollama provider: the only module that calls ollama.chat."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional

import ollama

from llm import config
from llm.types import ChatResult, Message, ToolCall, ToolSchema, public_message


def _options(
    temperature: Optional[float],
    max_tokens: Optional[int],
    num_ctx: Optional[int],
    top_k: Optional[int],
) -> Dict[str, Any]:
    """Only the options the caller set, so Ollama keeps its defaults for the rest."""
    options: Dict[str, Any] = {}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    if temperature is not None:
        options["temperature"] = temperature
    if top_k is not None:
        options["top_k"] = top_k
    return options


def _field(obj: Any, name: str) -> Any:
    """Read a field from an ollama response, whether it is a dict or a model."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _tool_calls(message: Any) -> List[ToolCall]:
    calls: List[ToolCall] = []
    for call in _field(message, "tool_calls") or []:
        function = _field(call, "function")
        name = str(_field(function, "name") or "")
        arguments = _field(function, "arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        calls.append(ToolCall(name=name, arguments=dict(arguments)))
    return calls


class OllamaProvider:
    name = "ollama"

    def _request(
        self,
        model: str,
        messages: List[Message],
        stream: bool,
        tools: Optional[List[ToolSchema]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [public_message(m) for m in messages],
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
        }
        if stream:
            kwargs["stream"] = True
        if tools is not None:
            kwargs["tools"] = tools
        if json_schema is not None:
            kwargs["format"] = json_schema
        if options:
            kwargs["options"] = options
        if config.OLLAMA_THINK is not None:
            kwargs["think"] = config.OLLAMA_THINK
        return ollama.chat(**kwargs)

    def chat(
        self,
        messages: List[Message],
        *,
        model: str,
        tools: Optional[List[ToolSchema]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> ChatResult:
        response = self._request(
            model,
            messages,
            stream=False,
            tools=tools,
            json_schema=json_schema,
            options=_options(temperature, max_tokens, num_ctx, top_k),
        )
        message = _field(response, "message")
        return ChatResult(
            content=str(_field(message, "content") or ""),
            tool_calls=_tool_calls(message),
            provider=self.name,
            model=model,
            stop_reason=str(_field(response, "done_reason") or ""),
        )

    def stream(
        self,
        messages: List[Message],
        *,
        model: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> Iterator[str]:
        chunks = self._request(
            model,
            messages,
            stream=True,
            options=_options(temperature, max_tokens, num_ctx, top_k),
        )
        for chunk in chunks:
            content = _field(_field(chunk, "message"), "content") or ""
            if content:
                yield content

    def warmup(self, model: str, num_ctx: Optional[int] = None) -> None:
        """Load the model into memory with a one-token request."""
        self._request(
            model,
            [{"role": "user", "content": "hi"}],
            stream=False,
            options=_options(None, 1, num_ctx, None),
        )
