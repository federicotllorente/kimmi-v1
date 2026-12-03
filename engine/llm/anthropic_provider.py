"""Anthropic provider: Claude models through the official ``anthropic`` SDK.

Translates Kimmi's internal (Ollama-shaped) messages and tool schemas to the
Messages API and back. Things that differ from Ollama and are handled here:

- System messages go in the top-level ``system`` parameter.
- Tool calls and results are paired by id. Ollama gives no ids, so calls
  without one get a generated id and the following ``tool`` messages are
  matched to them in order. Every ``tool_use`` must be answered, so calls
  Kimmi did not run (it runs only the first) get an "not run" result.
- Claude's own reply blocks (thinking, tool_use, fallback...) are replayed
  unchanged from ``ChatResult.provider_content``, as the API requires.
- Requests whose history has tool calls must declare those tools: when the
  caller passes no tools (the spoken summary after a tool), stub
  definitions are sent with ``tool_choice: none``.
- Sampling options (temperature, top_k) and Ollama options (num_ctx) are not
  sent: current Claude models reject sampling parameters.
- Thinking is always on in Opus 5.5; depth is set with ``effort``.
"""
from __future__ import annotations

import contextlib
import copy
import itertools
import json
import threading
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from llm import config
from llm.types import PROVIDER_CONTENT_KEY, ChatResult, Message, ToolCall, ToolSchema

PROVIDER_NAME = "anthropic"

# Models that accept the server-side refusal fallback (fallbacks="default").
_FALLBACK_MODELS = frozenset({
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
})

_NOT_RUN_RESULT = "Not run: only one tool runs per turn."

_ids = itertools.count(1)


class LLMUnavailableError(RuntimeError):
    """The provider cannot be used (no SDK, no credentials)."""


class LLMRefusalError(RuntimeError):
    """The model declined the request and produced no text."""


@contextlib.contextmanager
def _credentials_check():
    """The SDK only notices missing credentials at request time, as a TypeError."""
    try:
        yield
    except TypeError as exc:
        if "authentication" in str(exc).lower():
            raise LLMUnavailableError("no Anthropic credentials: set ANTHROPIC_API_KEY") from exc
        raise


def _get(block: Any, key: str) -> Any:
    """Read a field from a content block, whether a dict or an SDK object."""
    if isinstance(block, dict):
        return block.get(key)
    return getattr(block, key, None)


def strict_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of a JSON schema with ``additionalProperties: false`` on every object.

    Structured outputs require it; Ollama's ``format`` did not.
    """
    schema = copy.deepcopy(schema)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node.setdefault("additionalProperties", False)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(schema)
    return schema


def translate_tools(tools: List[ToolSchema]) -> List[Dict[str, Any]]:
    """Ollama/OpenAI tool schemas -> Anthropic tool definitions."""
    out = []
    for tool in tools:
        function = tool.get("function", tool)
        out.append({
            "name": function["name"],
            "description": function.get("description", ""),
            "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
        })
    return out


def _stub_tools(names: Set[str]) -> List[Dict[str, Any]]:
    return [
        {
            "name": name,
            "description": "Already used earlier in this conversation.",
            "input_schema": {"type": "object", "properties": {}},
        }
        for name in sorted(names)
    ]


def _arguments(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return dict(raw) if isinstance(raw, dict) else {}


def _is_tool_results(message: Dict[str, Any]) -> bool:
    content = message.get("content")
    return (
        message["role"] == "user"
        and isinstance(content, list)
        and all(_get(b, "type") == "tool_result" for b in content)
    )


def _answer_every_tool_use(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Give each tool_use a tool_result in the next message, as the API requires."""
    out: List[Dict[str, Any]] = []
    for i, message in enumerate(messages):
        out.append(message)
        if message["role"] != "assistant" or not isinstance(message["content"], list):
            continue
        ids = [_get(b, "id") for b in message["content"] if _get(b, "type") == "tool_use"]
        if not ids:
            continue
        nxt = messages[i + 1] if i + 1 < len(messages) else None
        if nxt is not None and _is_tool_results(nxt):
            answered = {_get(b, "tool_use_id") for b in nxt["content"]}
            nxt["content"] = list(nxt["content"]) + [
                {"type": "tool_result", "tool_use_id": tid, "content": _NOT_RUN_RESULT, "is_error": True}
                for tid in ids
                if tid not in answered
            ]
        else:
            out.append({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tid, "content": _NOT_RUN_RESULT, "is_error": True}
                    for tid in ids
                ],
            })
    return out


def translate_messages(
    messages: List[Message],
) -> Tuple[str, List[Dict[str, Any]], Set[str]]:
    """Internal messages -> (system text, API messages, tool names used in history)."""
    system_parts: List[str] = []
    out: List[Dict[str, Any]] = []
    used_tools: Set[str] = set()
    pending_ids: List[str] = []

    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if content is None:
            content = ""

        if role == "system":
            if str(content).strip():
                system_parts.append(str(content))
            continue

        if role == "assistant":
            raw = message.get(PROVIDER_CONTENT_KEY)
            if raw and raw[0] == PROVIDER_NAME:
                blocks = list(raw[1])
            else:
                blocks = []
                if str(content).strip():
                    blocks.append({"type": "text", "text": str(content)})
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    blocks.append({
                        "type": "tool_use",
                        "id": call.get("id") or f"toolu_kimmi_{next(_ids)}",
                        "name": function.get("name", ""),
                        "input": _arguments(function.get("arguments")),
                    })
            tool_uses = [b for b in blocks if _get(b, "type") == "tool_use"]
            pending_ids = [_get(b, "id") for b in tool_uses]
            used_tools.update(_get(b, "name") for b in tool_uses)
            if blocks:
                out.append({"role": "assistant", "content": blocks})
            continue

        if role == "tool":
            tool_use_id = message.get("tool_call_id") or (pending_ids.pop(0) if pending_ids else None)
            if tool_use_id is None:
                # A result with no call to attach to: keep it as plain context
                out.append({"role": "user", "content": f"Tool result:\n{content}"})
                continue
            block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": str(content) or "(empty)"}
            if out and _is_tool_results(out[-1]):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue

        # user (or anything else): skip empty text, the API rejects it
        if isinstance(content, str) and not content.strip():
            continue
        out.append({"role": "user", "content": content})

    # The conversation must start with a user turn
    while out and out[0]["role"] != "user":
        out.pop(0)

    return "\n\n".join(system_parts), _answer_every_tool_use(out), used_tools


class AnthropicProvider:
    name = PROVIDER_NAME

    def __init__(self) -> None:
        self._client = None
        self._lock = threading.Lock()

    def _get_client(self):
        with self._lock:
            if self._client is None:
                try:
                    import anthropic
                except ImportError as exc:
                    raise LLMUnavailableError("the anthropic package is not installed") from exc
                try:
                    # Credentials: ANTHROPIC_API_KEY (or the SDK's other sources)
                    self._client = anthropic.Anthropic(
                        timeout=config.CLAUDE_TIMEOUT_SEC,
                        max_retries=2,
                    )
                except Exception as exc:  # noqa: BLE001
                    raise LLMUnavailableError(f"Anthropic client unavailable: {exc}") from exc
            return self._client

    def _params(
        self,
        messages: List[Message],
        model: str,
        tools: Optional[List[ToolSchema]],
        json_schema: Optional[Dict[str, Any]],
        max_tokens: Optional[int],
    ) -> Dict[str, Any]:
        system, api_messages, used_tools = translate_messages(messages)
        params: Dict[str, Any] = {
            "model": model,
            "max_tokens": max(max_tokens or 0, config.CLAUDE_MIN_MAX_TOKENS),
            "messages": api_messages,
            # Caches the stable prefix (system prompt + tools + earlier turns)
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            params["system"] = system

        output_config: Dict[str, Any] = {}
        if config.CLAUDE_EFFORT:
            output_config["effort"] = config.CLAUDE_EFFORT
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": strict_schema(json_schema)}
        if output_config:
            params["output_config"] = output_config

        if tools:
            params["tools"] = translate_tools(tools)
        elif used_tools:
            params["tools"] = _stub_tools(used_tools)
            params["tool_choice"] = {"type": "none"}

        if config.CLAUDE_FALLBACKS and model in _FALLBACK_MODELS:
            params["betas"] = [config.CLAUDE_FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    def _messages_api(self, params: Dict[str, Any]):
        client = self._get_client()
        return client.beta.messages if "betas" in params else client.messages

    @staticmethod
    def _log_stop(model: str, message: Any) -> None:
        if _get(message, "stop_reason") == "refusal":
            details = _get(message, "stop_details")
            category = _get(details, "category") if details is not None else None
            print(f"  [LLM]: {model} declined the request (category={category})")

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
        params = self._params(messages, model, tools, json_schema, max_tokens)
        with _credentials_check():
            response = self._messages_api(params).create(**params)
        self._log_stop(model, response)

        blocks = list(response.content)
        text = "".join(_get(b, "text") or "" for b in blocks if _get(b, "type") == "text")
        calls = [
            ToolCall(name=_get(b, "name"), arguments=_arguments(_get(b, "input")), id=_get(b, "id"))
            for b in blocks
            if _get(b, "type") == "tool_use"
        ]
        return ChatResult(
            content=text,
            tool_calls=calls,
            provider=self.name,
            model=_get(response, "model") or model,
            stop_reason=_get(response, "stop_reason") or "",
            provider_content=blocks,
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
        params = self._params(messages, model, None, None, max_tokens)
        # Leaving the with block (end, or the caller stopping early on a
        # barge-in) closes the HTTP stream.
        spoke = False
        with _credentials_check(), self._messages_api(params).stream(**params) as stream:
            for text in stream.text_stream:
                if text:
                    spoke = True
                    yield text
            final = stream.get_final_message()
        self._log_stop(model, final)
        if not spoke and _get(final, "stop_reason") == "refusal":
            raise LLMRefusalError(f"{model} declined the request")

    def warmup(self, model: str, num_ctx: Optional[int] = None) -> None:
        """No model to load: check the key and the model id (free, no tokens)."""
        with _credentials_check():
            self._get_client().models.retrieve(model)
