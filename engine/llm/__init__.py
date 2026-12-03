"""Provider-agnostic LLM calls for Kimmi (ROADMAP_3).

Every chat call in the engine goes through here:

    from llm import chat, config, stream
    result = chat(messages, model=config.model_for("tools"), tools=tools, temperature=0)

The provider is picked from the model id: ``claude-*`` goes to Anthropic
(official SDK, key in ANTHROPIC_API_KEY), anything else to Ollama. Calls to
Claude fall back to the local model when Claude can't answer (llm/fallback.py).
Embeddings are not part of this layer: they stay on Ollama (tools/memory.py).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

from llm import config, fallback
from llm.anthropic_provider import AnthropicProvider, LLMRefusalError, LLMUnavailableError
from llm.ollama_provider import OllamaProvider
from llm.types import ChatResult, Message, ToolCall, ToolSchema

__all__ = [
    "ChatResult",
    "LLMRefusalError",
    "LLMUnavailableError",
    "Message",
    "ToolCall",
    "ToolSchema",
    "chat",
    "config",
    "fallback",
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
    fallback_to_local: bool = True,
) -> ChatResult:
    """One complete reply. ``json_schema`` asks for structured JSON in ``content``.

    ``num_ctx`` and ``top_k`` are hints: providers without them ignore them.
    ``fallback_to_local=False``: let Claude's errors through (a job where the
    user chose Claude explicitly must not quietly run on the local model).
    """
    kwargs = dict(
        tools=tools,
        json_schema=json_schema,
        temperature=temperature,
        max_tokens=max_tokens,
        num_ctx=num_ctx,
        top_k=top_k,
    )
    if is_claude(model) and fallback_to_local:
        local_model = config.local_model_for("tools" if tools else "chat")
        return fallback.chat(_anthropic, _ollama, local_model, messages, model=model, **kwargs)
    return provider_for(model).chat(messages, model=model, **kwargs)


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
    kwargs = dict(temperature=temperature, max_tokens=max_tokens, num_ctx=num_ctx, top_k=top_k)
    if is_claude(model):
        local_model = config.local_model_for("chat")
        return fallback.stream(_anthropic, _ollama, local_model, messages, model=model, **kwargs)
    return _ollama.stream(messages, model=model, **kwargs)


def warmup(model: str, num_ctx: Optional[int] = None) -> None:
    """Pay the model's load cost now instead of on the first turn."""
    provider_for(model).warmup(model, num_ctx=num_ctx)
