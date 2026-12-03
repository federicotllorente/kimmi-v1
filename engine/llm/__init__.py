"""Provider-agnostic LLM calls for Kimmi (ROADMAP_3).

Every chat call in the engine goes through here:

    from llm import chat, stream
    result = chat(messages, model=config.LLM_MODEL, tools=tools, temperature=0)

The provider is picked from the model id: ``claude-*`` goes to Anthropic
(official SDK, key in ANTHROPIC_API_KEY), anything else to Ollama.
Embeddings are not part of this layer: they stay on Ollama (tools/memory.py).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

from llm import config
from llm.anthropic_provider import AnthropicProvider, LLMUnavailableError
from llm.ollama_provider import OllamaProvider
from llm.types import ChatResult, Message, ToolCall, ToolSchema

__all__ = [
    "ChatResult",
    "LLMUnavailableError",
    "Message",
    "ToolCall",
    "ToolSchema",
    "chat",
    "config",
    "is_claude",
    "provider_for",
    "stream",
    "warmup",
]

_ollama = OllamaProvider()
_anthropic = AnthropicProvider()


def is_claude(model: str) -> bool:
    return model.strip().lower().startswith("claude-")


def provider_for(model: str):
    """The provider that serves this model id."""
    return _anthropic if is_claude(model) else _ollama


def chat(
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
    """One complete reply. ``json_schema`` asks for structured JSON in ``content``.

    ``num_ctx`` and ``top_k`` are hints: providers without them ignore them.
    """
    return provider_for(model).chat(
        messages,
        model=model,
        tools=tools,
        json_schema=json_schema,
        temperature=temperature,
        max_tokens=max_tokens,
        num_ctx=num_ctx,
        top_k=top_k,
    )


def stream(
    messages: List[Message],
    *,
    model: str,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    num_ctx: Optional[int] = None,
    top_k: Optional[int] = None,
) -> Iterator[str]:
    """Text chunks as they arrive. Stop iterating to cancel (barge-in)."""
    return provider_for(model).stream(
        messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        num_ctx=num_ctx,
        top_k=top_k,
    )


def warmup(model: str, num_ctx: Optional[int] = None) -> None:
    """Pay the model's load cost now instead of on the first turn."""
    provider_for(model).warmup(model, num_ctx=num_ctx)
