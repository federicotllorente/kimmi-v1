"""Which model each role uses, the active provider, and generation options.

ROADMAP_3 phase C. Sources, the first one that sets a value wins:

1. Environment variables (``KIMMI_LLM_ACTIVE``, ``KIMMI_LLM_<ROLE>_MODEL``...).
2. ``engine/.env``: a gitignored file of ``KEY=value`` lines, loaded into the
   environment at import (a variable already set in the environment wins).
   The place for ``ANTHROPIC_API_KEY`` if it isn't in the shell profile.
3. The last provider chosen by voice, tray or MQTT
   (``engine/.kimmi_cache/llm_state.json``), for ``active`` only.
4. ``engine/llm.toml`` (gitignored; copy ``llm.example.toml``).
5. The defaults below: everything local.

Roles: ``chat``, ``tools`` and ``summarize`` follow the active provider and
switch at runtime; ``router``, ``followup``, ``memory_extract`` and
``translate`` are short, frequent calls pinned in ``[roles]`` (local by default).
Callers ask ``model_for(role)`` on every call, never at import time.
"""
from __future__ import annotations

import json
import os
import threading
import tomllib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ENGINE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ENGINE_DIR / ".env"
CONFIG_FILE = ENGINE_DIR / "llm.toml"
STATE_FILE = ENGINE_DIR / ".kimmi_cache" / "llm_state.json"


def load_env_file(path: Path) -> List[str]:
    """Set the ``KEY=value`` lines of ``path`` in os.environ; return the names set.

    Variables already in the environment are left alone. Blank lines, ``#``
    comments and an optional ``export`` prefix are accepted; values may be quoted.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    loaded = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


ENV_FILE_KEYS = load_env_file(ENV_FILE)


def _env(name: str, default: str) -> str:
    value = (os.environ.get(name) or "").strip()
    return value or default


def _read_toml(path: Path) -> Dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"  [LLM]: ignoring {path.name} ({exc})")
        return {}


# --- Roles and providers ----------------------------------------------------
PROVIDERS = ("local", "claude")
HOT_ROLES = ("chat", "tools", "summarize")
PINNED_ROLES = ("router", "followup", "memory_extract", "translate")
ROLES = HOT_ROLES + PINNED_ROLES

# One model for everything local (intent, chat, tools). On an 8 GB GPU the 14B
# did not fit (38% ran on CPU, ~40 s per tools turn) and loading it evicted the
# 3B. The 7B (4.8 GB) runs 100% on the GPU and calls tools reliably.
_DEFAULTS: Dict[str, Any] = {
    "active": "local",
    "local": {"chat": "qwen2.5:7b", "tools": "qwen2.5:7b"},
    "claude": {"chat": "claude-opus-5-5", "tools": "claude-opus-5-5", "effort": "low"},
    "roles": {role: "local" for role in PINNED_ROLES},
}

_file = _read_toml(CONFIG_FILE)


def _section(name: str) -> Dict[str, Any]:
    merged = dict(_DEFAULTS[name])
    value = _file.get(name)
    if isinstance(value, dict):
        merged.update(value)
    return merged


_PROVIDER_MODELS = {name: _section(name) for name in PROVIDERS}
_ROLE_PROVIDERS = _section("roles")


def _provider_model(provider: str, role: str) -> str:
    table = _PROVIDER_MODELS[provider]
    model = table.get(role) or table.get("chat")
    return str(model)


def model_for(role: str) -> str:
    """The model id that serves ``role`` right now (a ``claude-*`` id runs on Claude)."""
    if role not in ROLES:
        raise ValueError(f"unknown LLM role {role!r}")
    pinned = (os.environ.get(f"KIMMI_LLM_{role.upper()}_MODEL") or "").strip()
    if pinned:
        return pinned
    if role in HOT_ROLES:
        return _provider_model(active(), role)
    choice = str(_ROLE_PROVIDERS.get(role) or "local").strip()
    if choice == "active":
        return _provider_model(active(), role)
    if choice in PROVIDERS:
        return _provider_model(choice, role)
    return choice  # a model id written directly in [roles]


def local_model_for(role: str) -> str:
    """The local model for ``role``: where the fallback goes when Claude fails."""
    return _provider_model("local", role)


# --- Active provider (switchable at runtime) --------------------------------
_lock = threading.Lock()
_listeners: List[Callable[[str], None]] = []


def _initial_active() -> Tuple[str, str]:
    from_env = _env("KIMMI_LLM_ACTIVE", "").lower()
    if from_env in PROVIDERS:
        return from_env, "KIMMI_LLM_ACTIVE"
    try:
        saved = json.loads(STATE_FILE.read_text(encoding="utf-8")).get("active")
    except (OSError, ValueError, AttributeError):
        saved = None
    if saved in PROVIDERS:
        return saved, STATE_FILE.name
    from_file = str(_file.get("active") or "").strip().lower()
    if from_file in PROVIDERS:
        return from_file, CONFIG_FILE.name
    return "local", "default"


_active, ACTIVE_SOURCE = _initial_active()


def active() -> str:
    return _active


def set_active(provider: str, persist: bool = True) -> bool:
    """Switch the provider of the hot roles. Returns True if it changed."""
    global _active
    provider = provider.strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}")
    with _lock:
        changed = provider != _active
        _active = provider
    if persist:
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(json.dumps({"active": provider}), encoding="utf-8")
        except OSError as exc:
            print(f"  [LLM]: could not save the provider choice ({exc})")
    if changed:
        for listener in list(_listeners):
            try:
                listener(provider)
            except Exception as exc:  # noqa: BLE001
                print(f"  [LLM]: provider listener failed ({exc})")
    return changed


def on_active_change(listener: Callable[[str], None]) -> None:
    """Call ``listener(provider)`` after every switch."""
    _listeners.append(listener)


def claude_ready() -> Tuple[bool, str]:
    """Whether Claude can be used at all: the SDK is installed and a key is set."""
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False, "the anthropic package is not installed"
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return False, "ANTHROPIC_API_KEY is not set (environment or engine/.env)"
    return True, ""


def snapshot() -> Dict[str, Any]:
    """The selection as published on kimmi/llm/state."""
    ready, reason = claude_ready()
    return {
        "active": active(),
        "models": {role: model_for(role) for role in ROLES},
        "claude_ready": ready,
        "claude_reason": reason,
    }


# --- Generation options -----------------------------------------------------
# An explicit num_ctx keeps Ollama from re-deciding the context on every request.
# num_predict caps the reply: it's voice, not an essay.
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
# The API key comes from ANTHROPIC_API_KEY (environment or engine/.env),
# never from llm.toml or any versioned file.

# Model for the research jobs (tools/llm_cloud.py); the voice roles use llm.toml.
CLAUDE_MODEL = _env("KIMMI_CLAUDE_MODEL", "claude-opus-5-5")

# Opus 5.5 always thinks; effort is the only depth control (its default is
# "medium"). Voice wants short turns, so "low" unless overridden.
CLAUDE_EFFORT = _env("KIMMI_CLAUDE_EFFORT", str(_PROVIDER_MODELS["claude"].get("effort") or "low"))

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

# After Claude fails (no network, 5xx, timeout), calls go straight to the local
# model for this long instead of retrying Claude on every turn.
CLAUDE_RETRY_AFTER_SEC = float(_env("KIMMI_CLAUDE_RETRY_AFTER_SEC", "60"))
