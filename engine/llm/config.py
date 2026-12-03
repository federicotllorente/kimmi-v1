"""Which model each role uses, and the default generation options.

ROADMAP_3 phases A-B: the values that used to live in assistant.py, plus the
Claude settings. Phase C adds a config file, more roles and hot switching.

Until then, env vars pick the models (a ``claude-*`` id runs on Claude):
    KIMMI_LLM_FAST_MODEL   chat replies, intent router, soft memory
    KIMMI_LLM_TOOLS_MODEL  the tools call and the reply after a tool
"""
from __future__ import annotations

import os
from typing import Optional


def _env(name: str, default: str) -> str:
    value = (os.environ.get(name) or "").strip()
    return value or default

# One model for everything (intent, chat, tools). On an 8 GB GPU the 14B did not
# fit (38% ran on CPU, ~40 s per tools turn) and loading it evicted the 3B.
# The 7B (4.8 GB) runs 100% on the GPU and calls tools reliably.
# Two names kept so each role can be changed independently later.
FAST_MODEL = _env("KIMMI_LLM_FAST_MODEL", "qwen2.5:7b")
LLM_MODEL = _env("KIMMI_LLM_TOOLS_MODEL", "qwen2.5:7b")

# num_ctx explícito evita que Ollama redecida el contexto en cada request.
# num_predict acota la respuesta: es voz, no un ensayo.
# 4096 = Ollama's default, used by every call that sets no num_ctx (intent,
# soft memory, docs, research). A different value would force a model reload.
LLM_CHAT_OPTIONS = {
    "num_ctx": 4096,
    "num_predict": 96,
    "temperature": 0.6,
    "top_k": 20,
}

# Ollama keeps models loaded this long after the last call.
OLLAMA_KEEP_ALIVE = "24h"

# "Thinking" models (qwen3, ...) reason before answering by default, which adds
# seconds per call. None = leave Ollama's default; the evals set False.
OLLAMA_THINK: Optional[bool] = None


# --- Claude (Anthropic API) -------------------------------------------------
# Any model id starting with "claude-" goes to the Anthropic provider.
# The API key comes from ANTHROPIC_API_KEY (never from a file in this repo).
CLAUDE_MODEL = _env("KIMMI_CLAUDE_MODEL", "claude-opus-5-5")

# Opus 5.5 always thinks; effort is the only depth control (its default is
# "medium"). Voice wants short turns, so "low" unless overridden.
CLAUDE_EFFORT = _env("KIMMI_CLAUDE_EFFORT", "low")

# Callers pass max_tokens sized for a 7B that does not think (96 for a spoken
# reply). Claude's thinking counts against max_tokens too, so a budget that
# small could end the turn before any text. This is the floor sent to Claude;
# reply length is kept short by the system prompt instead.
CLAUDE_MIN_MAX_TOKENS = int(_env("KIMMI_CLAUDE_MIN_MAX_TOKENS", "4096"))

# Seconds per request (the SDK default is 10 minutes: far too long for voice;
# 60 leaves room for the background research synthesis).
CLAUDE_TIMEOUT_SEC = float(_env("KIMMI_CLAUDE_TIMEOUT_SEC", "60"))

# Server-side fallback on a refusal: the API re-runs the request on a fallback
# model chosen by refusal category (beta). Set KIMMI_CLAUDE_FALLBACKS=0 to disable.
CLAUDE_FALLBACKS = _env("KIMMI_CLAUDE_FALLBACKS", "1") not in ("0", "false", "no", "off")
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
