"""Provider-neutral shapes for LLM requests and replies.

The internal message format is the one Kimmi already used with Ollama:
``{"role": "system"|"user"|"assistant"|"tool", "content": str}``, plus
``"tool_calls": [{"function": {"name", "arguments"}}]`` on assistant messages.
Tool schemas stay in the Ollama/OpenAI shape
(``{"type": "function", "function": {name, description, parameters}}``).
Each provider translates to and from its own API.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

Message = Dict[str, Any]
ToolSchema = Dict[str, Any]


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any]
    # Set by providers whose API pairs calls and results by id (Anthropic).
    id: Optional[str] = None

    def to_message(self) -> Dict[str, Any]:
        call: Dict[str, Any] = {"function": {"name": self.name, "arguments": self.arguments}}
        if self.id is not None:
            call["id"] = self.id
        return call


@dataclass
class ChatResult:
    content: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    provider: str = ""
    model: str = ""

    def message(self) -> Message:
        """The assistant message to append to the history."""
        msg: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [call.to_message() for call in self.tool_calls]
        return msg
