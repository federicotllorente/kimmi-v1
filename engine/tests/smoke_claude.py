"""Live smoke test of the Claude provider: costs a few cents of tokens.

Covers what the offline tests cannot: the real API accepting our requests.
Needs ANTHROPIC_API_KEY. From engine/:

    proj-env/bin/python tests/smoke_claude.py [--model claude-opus-5-5]
"""
from __future__ import annotations

import argparse
import json
import time

import _common  # noqa: F401  (sets sys.path)

import llm
from llm import config
from tools.tool_calls import request_tool_call

CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "exec_python_repl",
        "description": "ONLY for calculations. Restricted Python.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}, "reset_session": {"type": "boolean"}},
            "required": ["code"],
        },
    },
}
SYSTEM = "Eres Kimmi, un asistente de voz. Responde en una o dos frases cortas, sin markdown."


def step(title: str) -> float:
    print(f"\n== {title}")
    return time.time()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=config.CLAUDE_MODEL)
    model = parser.parse_args().model
    llm.warmup(model)
    print(f"model: {model} | effort: {config.CLAUDE_EFFORT} | fallbacks: {config.CLAUDE_FALLBACKS}")

    t = step("1. streamed spoken reply")
    first = None
    text = ""
    for chunk in llm.stream(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Hola, ¿me escuchas?"}],
        model=model,
        temperature=0.6,
        max_tokens=96,
    ):
        first = first or time.time()
        text += chunk
    print(f"  {text!r}\n  first chunk {first - t:.2f}s, total {time.time() - t:.2f}s")
    assert text.strip(), "empty streamed reply"

    t = step("2. structured output (forced tool path)")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "¿Cuánto es tres por doce más dos por veinte?"},
    ]
    result = request_tool_call(messages, [CALC_TOOL], model, 4096)
    call = result.tool_calls[0]
    print(f"  {call.name}({call.arguments})  {time.time() - t:.2f}s")
    assert call.name == "exec_python_repl" and call.arguments.get("code")

    t = step("3. tools call chosen by the model")
    tools = [CALC_TOOL, {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    }]
    result = request_tool_call(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Busca el pinout del ESP32"}],
        tools,
        model,
        4096,
    )
    assert result.tool_calls, f"no tool call: {result.content!r}"
    call = result.tool_calls[0]
    print(f"  {call.name}({call.arguments}) id={call.id}  {time.time() - t:.2f}s")

    t = step("4. spoken reply after the tool (replayed blocks + stub tools)")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Busca el pinout del ESP32"},
        result.message(),
        {"role": "tool", "content": json.dumps({"results": ["ESP32 DevKit pinout: GPIO 0-39, 3V3, GND"]})},
    ]
    reply = "".join(llm.stream(messages, model=model, max_tokens=96))
    print(f"  {reply!r}  {time.time() - t:.2f}s")
    assert reply.strip(), "empty reply after tool"

    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
