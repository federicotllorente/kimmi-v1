"""Which model each role uses, and the default generation options.

Phase A of ROADMAP_3: the same values that used to live in assistant.py.
Later phases add a config file, more roles and hot switching.
"""
from __future__ import annotations

from typing import Optional

# One model for everything (intent, chat, tools). On an 8 GB GPU the 14B did not
# fit (38% ran on CPU, ~40 s per tools turn) and loading it evicted the 3B.
# The 7B (4.8 GB) runs 100% on the GPU and calls tools reliably.
# Two names kept so each role can be changed independently later.
FAST_MODEL = "qwen2.5:7b"
LLM_MODEL = "qwen2.5:7b"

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
