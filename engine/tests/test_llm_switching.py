"""Offline tests for ROADMAP_3 phase C: roles, provider switch, fallback, voice command.

No API key, no Ollama, no tokens. Run from engine/:
    proj-env/bin/python -m unittest tests.test_llm_switching -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import anthropic  # noqa: E402
import httpx  # noqa: E402

from llm import config, fallback  # noqa: E402
from llm.types import ChatResult  # noqa: E402
from locale_config import LOCALES, match_llm_command  # noqa: E402


def connection_error():
    return anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))


class FakeProvider:
    """Records calls; ``outcomes`` are returned (or raised) in order."""

    def __init__(self, name, outcomes=None):
        self.name = name
        self.outcomes = list(outcomes or [])
        self.calls = []

    def _next(self):
        outcome = self.outcomes.pop(0) if self.outcomes else ChatResult(content=f"{self.name} reply")
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def chat(self, messages, *, model, **kwargs):
        self.calls.append(model)
        return self._next()

    def stream(self, messages, *, model, **kwargs):
        self.calls.append(model)
        outcome = self._next()
        if isinstance(outcome, ChatResult):
            outcome = [outcome.content]
        for piece in outcome:
            if isinstance(piece, BaseException):
                raise piece
            yield piece


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(config, "STATE_FILE", Path(self.tmp.name) / "llm_state.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(config.set_active, config.active(), False)

    def test_hot_roles_follow_the_switch_and_pinned_roles_do_not(self):
        config.set_active("local", persist=False)
        local_router = config.model_for("router")
        config.set_active("claude", persist=False)
        self.assertTrue(config.model_for("chat").startswith("claude-"))
        self.assertTrue(config.model_for("tools").startswith("claude-"))
        self.assertTrue(config.model_for("summarize").startswith("claude-"))
        self.assertEqual(config.model_for("router"), local_router)
        self.assertFalse(config.model_for("memory_extract").startswith("claude-"))

    def test_env_pins_a_role(self):
        with mock.patch.dict(os.environ, {"KIMMI_LLM_TOOLS_MODEL": "qwen2.5:14b"}):
            config.set_active("claude", persist=False)
            self.assertEqual(config.model_for("tools"), "qwen2.5:14b")

    def test_switch_is_saved_and_listeners_hear_it(self):
        heard = []
        config.on_active_change(heard.append)
        self.addCleanup(config._listeners.remove, heard.append)
        config.set_active("local", persist=False)
        self.assertTrue(config.set_active("claude"))
        self.assertFalse(config.set_active("claude"))
        self.assertEqual(heard, ["claude"])
        self.assertIn('"claude"', config.STATE_FILE.read_text())

    def test_unknown_provider_or_role(self):
        with self.assertRaises(ValueError):
            config.set_active("gpt")
        with self.assertRaises(ValueError):
            config.model_for("nope")

    def test_env_file_never_overrides_the_environment(self):
        env_file = Path(self.tmp.name) / ".env"
        env_file.write_text(
            "# comment\nexport KIMMI_TEST_A='from file'\nKIMMI_TEST_B=from file\nnot a line\n",
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"KIMMI_TEST_B": "from shell"}):
            loaded = config.load_env_file(env_file)
            self.assertEqual(loaded, ["KIMMI_TEST_A"])
            self.assertEqual(os.environ["KIMMI_TEST_A"], "from file")
            self.assertEqual(os.environ["KIMMI_TEST_B"], "from shell")
        os.environ.pop("KIMMI_TEST_A", None)


class FallbackTests(unittest.TestCase):
    def setUp(self):
        fallback.reset()
        self.notices = []
        fallback.set_notifier(lambda kind, detail: self.notices.append(kind))
        self.addCleanup(fallback.set_notifier, None)
        self.addCleanup(fallback.reset)

    def test_network_error_goes_local_and_pauses_claude(self):
        claude = FakeProvider("claude", [connection_error()])
        local = FakeProvider("local")
        result = fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
        self.assertEqual(result.content, "local reply")
        self.assertFalse(fallback.claude_online())
        # Next turn: Claude isn't even tried, and the user isn't told again
        fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
        self.assertEqual(claude.calls, ["claude-opus-5-5"])
        self.assertEqual(local.calls, ["qwen", "qwen"])
        self.assertEqual(self.notices, ["network"])

    def test_claude_comes_back_after_the_pause(self):
        claude = FakeProvider("claude", [connection_error()])
        local = FakeProvider("local")
        with mock.patch.object(config, "CLAUDE_RETRY_AFTER_SEC", 0.0), \
                mock.patch("tools.connectivity.check_internet", return_value={"ok": True}):
            fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
            result = fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
        self.assertEqual(result.content, "claude reply")
        self.assertTrue(fallback.claude_online())

    def test_no_internet_extends_the_pause(self):
        claude = FakeProvider("claude", [connection_error()])
        local = FakeProvider("local")
        with mock.patch.object(config, "CLAUDE_RETRY_AFTER_SEC", 0.0):
            fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
        with mock.patch("tools.connectivity.check_internet", return_value={"ok": False}):
            fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
        self.assertEqual(len(claude.calls), 1)

    def test_refusal_goes_local_without_pausing(self):
        refusal = ChatResult(content="", stop_reason="refusal")
        claude = FakeProvider("claude", [refusal])
        local = FakeProvider("local")
        result = fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
        self.assertEqual(result.content, "local reply")
        self.assertTrue(fallback.claude_online())
        self.assertEqual(self.notices, ["refusal"])

    def test_bad_request_is_answered_locally_but_not_an_outage(self):
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com"))
        error = anthropic.BadRequestError("bad", response=response, body=None)
        claude = FakeProvider("claude", [error])
        local = FakeProvider("local")
        fallback.chat(claude, local, "qwen", [], model="claude-opus-5-5")
        self.assertTrue(fallback.claude_online())

    def test_other_exceptions_are_not_swallowed(self):
        claude = FakeProvider("claude", [KeyError("bug")])
        with self.assertRaises(KeyError):
            fallback.chat(claude, FakeProvider("local"), "qwen", [], model="claude-opus-5-5")

    def test_stream_falls_back_before_any_text(self):
        claude = FakeProvider("claude", [[connection_error()]])
        local = FakeProvider("local")
        text = "".join(fallback.stream(claude, local, "qwen", [], model="claude-opus-5-5"))
        self.assertEqual(text, "local reply")

    def test_stream_does_not_repeat_spoken_text(self):
        claude = FakeProvider("claude", [["Hola, ", connection_error()]])
        local = FakeProvider("local")
        text = "".join(fallback.stream(claude, local, "qwen", [], model="claude-opus-5-5"))
        self.assertEqual(text, "Hola, ")
        self.assertEqual(local.calls, [])


class VoiceCommandTests(unittest.TestCase):
    def test_commands(self):
        cases = {
            "Hey Kimmi, use Claude": "claude",
            "switch to Claude please": "claude",
            "cambiá a Claude.": "claude",
            "use cloud": "claude",
            "switch to the local model": "local",
            "volvé al modelo local": "local",
            "go back to local": "local",
            "which model are you using?": "status",
            "¿qué modelo estás usando?": "status",
            "use the local file": None,
            "use Claude to summarize this": None,
            "I like cloud computing": None,
            "switch to English": None,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(match_llm_command(text), expected)

    def test_every_locale_has_the_phrases(self):
        keys = {
            "llm_switched_claude", "llm_switched_local", "llm_already_claude",
            "llm_already_local", "llm_claude_unavailable", "llm_status",
            "llm_name_claude", "llm_name_local", "llm_fallback", "llm_refused",
        }
        for loc in LOCALES.values():
            with self.subTest(locale=loc.code):
                self.assertTrue(keys <= set(loc.spoken))


class ProviderStreamRefusalTests(unittest.TestCase):
    def test_refusal_without_text_raises(self):
        from llm.anthropic_provider import AnthropicProvider, LLMRefusalError

        final = SimpleNamespace(stop_reason="refusal", stop_details=None)

        class FakeStream:
            text_stream = iter([])

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return final

        provider = AnthropicProvider()
        messages_api = SimpleNamespace(stream=lambda **params: FakeStream())
        provider._client = SimpleNamespace(messages=messages_api, beta=SimpleNamespace(messages=messages_api))
        with self.assertRaises(LLMRefusalError):
            list(provider.stream([{"role": "user", "content": "x"}], model="claude-opus-5-5"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
