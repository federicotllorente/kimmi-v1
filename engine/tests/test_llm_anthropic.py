"""Offline tests for the Anthropic provider's translation (no API key, no tokens).

Run from engine/:  proj-env/bin/python -m unittest tests.test_llm_anthropic -v
(or directly: proj-env/bin/python tests/test_llm_anthropic.py)
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import llm  # noqa: E402
from llm import config  # noqa: E402
from llm.anthropic_provider import (  # noqa: E402
    AnthropicProvider,
    strict_schema,
    translate_messages,
    translate_tools,
)
from llm.types import PROVIDER_CONTENT_KEY, public_message  # noqa: E402

TOOL = {
    "type": "function",
    "function": {
        "name": "exec_python_repl",
        "description": "Calculations.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}, "reset_session": {"type": "boolean"}},
            "required": ["code"],
        },
    },
}


class FakeMessages:
    """Records the request and returns a canned SDK-like response."""

    def __init__(self, response):
        self.response = response
        self.params = None

    def create(self, **params):
        self.params = params
        return self.response


def fake_response(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), model="claude-opus-5-5", stop_reason=stop_reason, stop_details=None)


def provider_with(response):
    provider = AnthropicProvider()
    messages = FakeMessages(response)
    provider._client = SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))
    return provider, messages


class RoutingTests(unittest.TestCase):
    def test_model_id_picks_provider(self):
        self.assertEqual(llm.provider_for("claude-opus-5-5").name, "anthropic")
        self.assertEqual(llm.provider_for("qwen2.5:7b").name, "ollama")


class TranslateMessagesTests(unittest.TestCase):
    def test_system_messages_go_to_system_param(self):
        system, msgs, _ = translate_messages([
            {"role": "system", "content": "You are Kimmi."},
            {"role": "system", "content": "Reply with JSON."},
            {"role": "user", "content": "hola"},
        ])
        self.assertEqual(system, "You are Kimmi.\n\nReply with JSON.")
        self.assertEqual(msgs, [{"role": "user", "content": "hola"}])

    def test_ollama_tool_round_trip_gets_ids(self):
        _, msgs, used = translate_messages([
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "exec_python_repl", "arguments": {"code": "2+2"}}},
            ]},
            {"role": "tool", "content": "4"},
        ])
        self.assertEqual(used, {"exec_python_repl"})
        tool_use = msgs[1]["content"][0]
        self.assertEqual(tool_use["type"], "tool_use")
        self.assertEqual(tool_use["input"], {"code": "2+2"})
        self.assertEqual(len(msgs[1]["content"]), 1, "empty text must not become a block")
        result = msgs[2]["content"][0]
        self.assertEqual(result["type"], "tool_result")
        self.assertEqual(result["tool_use_id"], tool_use["id"])
        self.assertEqual(result["content"], "4")

    def test_every_tool_use_is_answered(self):
        # Kimmi runs only the first call; the second must still get a result
        _, msgs, _ = translate_messages([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "function": {"name": "t1", "arguments": {}}},
                {"id": "b", "function": {"name": "t2", "arguments": {}}},
            ]},
            {"role": "tool", "content": "done"},
        ])
        results = msgs[2]["content"]
        self.assertEqual([r["tool_use_id"] for r in results], ["a", "b"])
        self.assertTrue(results[1]["is_error"])

    def test_raw_blocks_are_replayed_unchanged(self):
        thinking = SimpleNamespace(type="thinking", thinking="", signature="sig")
        tool_use = SimpleNamespace(type="tool_use", id="toolu_1", name="exec_python_repl", input={"code": "1"})
        _, msgs, _ = translate_messages([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", PROVIDER_CONTENT_KEY: ("anthropic", [thinking, tool_use])},
            {"role": "tool", "content": "1"},
        ])
        self.assertIs(msgs[1]["content"][0], thinking)
        self.assertEqual(msgs[2]["content"][0]["tool_use_id"], "toolu_1")

    def test_leading_assistant_and_empty_user_are_dropped(self):
        _, msgs, _ = translate_messages([
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "  "},
            {"role": "user", "content": "hello"},
        ])
        self.assertEqual(msgs, [{"role": "user", "content": "hello"}])


class SchemaTests(unittest.TestCase):
    def test_strict_schema_closes_objects_without_mutating(self):
        original = TOOL["function"]["parameters"]
        strict = strict_schema(original)
        self.assertFalse(strict["additionalProperties"])
        self.assertNotIn("additionalProperties", original)

    def test_translate_tools(self):
        self.assertEqual(translate_tools([TOOL])[0]["input_schema"], TOOL["function"]["parameters"])


class RequestTests(unittest.TestCase):
    def test_params_drop_sampling_and_add_effort_floor_fallbacks(self):
        text = SimpleNamespace(type="text", text="hola")
        provider, fake = provider_with(fake_response(text))
        result = provider.chat(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            model="claude-opus-5-5",
            temperature=0.6,
            top_k=20,
            num_ctx=4096,
            max_tokens=96,
        )
        params = fake.params
        for key in ("temperature", "top_k", "num_ctx", "options"):
            self.assertNotIn(key, params)
        self.assertEqual(params["max_tokens"], config.CLAUDE_MIN_MAX_TOKENS)
        self.assertEqual(params["output_config"]["effort"], config.CLAUDE_EFFORT)
        if config.CLAUDE_FALLBACKS:
            self.assertEqual(params["fallbacks"], "default")
        self.assertEqual(params["system"], "s")
        self.assertEqual(result.content, "hola")
        self.assertEqual(result.provider, "anthropic")

    def test_json_schema_becomes_structured_output(self):
        text = SimpleNamespace(type="text", text='{"request": "x"}')
        provider, fake = provider_with(fake_response(text))
        schema = {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}
        provider.chat([{"role": "user", "content": "u"}], model="claude-opus-5-5", json_schema=schema)
        fmt = fake.params["output_config"]["format"]
        self.assertEqual(fmt["type"], "json_schema")
        self.assertFalse(fmt["schema"]["additionalProperties"])

    def test_tool_use_reply_parsed_and_replayable(self):
        thinking = SimpleNamespace(type="thinking", thinking="", signature="sig")
        tool_use = SimpleNamespace(type="tool_use", id="toolu_9", name="exec_python_repl", input={"code": "2+2"})
        provider, fake = provider_with(fake_response(thinking, tool_use, stop_reason="tool_use"))
        result = provider.chat([{"role": "user", "content": "2+2"}], model="claude-opus-5-5", tools=[TOOL])
        self.assertEqual(fake.params["tools"][0]["name"], "exec_python_repl")
        self.assertNotIn("tool_choice", fake.params, "never force a tool on Claude")
        self.assertEqual(result.tool_calls[0].id, "toolu_9")
        self.assertEqual(result.tool_calls[0].arguments, {"code": "2+2"})
        message = result.message()
        self.assertEqual(public_message(message)["tool_calls"][0]["id"], "toolu_9")
        self.assertNotIn(PROVIDER_CONTENT_KEY, public_message(message))

    def test_history_with_tools_but_no_tools_param_gets_stubs(self):
        text = SimpleNamespace(type="text", text="Son 4.")
        provider, fake = provider_with(fake_response(text))
        provider.chat(
            [
                {"role": "user", "content": "2+2"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "exec_python_repl", "arguments": {"code": "2+2"}}},
                ]},
                {"role": "tool", "content": "4"},
            ],
            model="claude-opus-5-5",
        )
        self.assertEqual([t["name"] for t in fake.params["tools"]], ["exec_python_repl"])
        self.assertEqual(fake.params["tool_choice"], {"type": "none"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
