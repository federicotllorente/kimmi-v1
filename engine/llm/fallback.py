"""Fall back to the local model when Claude can't answer (ROADMAP_3 §7).

Wraps every call to a ``claude-*`` model:

- Network error, timeout, 5xx, rate limit, no key or a rejected key: the same
  call runs on the local model, and Claude is skipped for
  ``CLAUDE_RETRY_AFTER_SEC`` so the next turns don't wait on it again. Without
  internet the pause is extended (``tools/connectivity.py``).
- A refusal the server-side fallback didn't resolve: the call runs locally;
  Claude stays in use for the next turns.
- A streamed reply that already spoke some text when Claude fails is not
  repeated: it ends there.

The notifier (set by assistant.py) tells the user once per outage, plus once
per refusal, and the ``on_change`` listeners learn when Claude goes down or
comes back (kimmi/llm/state).
"""
from __future__ import annotations

import contextlib
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

from llm import config
from llm.anthropic_provider import LLMRefusalError, LLMUnavailableError
from llm.types import ChatResult

# kind: "unavailable" (no key / no SDK), "network", "server", "refusal", "error"
Notifier = Callable[[str, str], None]

_lock = threading.Lock()
_down_until = 0.0
_down_kind = ""
_notifier: Optional[Notifier] = None
_listeners: List[Callable[[bool], None]] = []


def set_notifier(notifier: Optional[Notifier]) -> None:
    global _notifier
    _notifier = notifier


def on_change(listener: Callable[[bool], None]) -> None:
    """Call ``listener(online)`` when Claude is marked down or back up."""
    _listeners.append(listener)


def claude_online() -> bool:
    """False from a failure until a Claude call works again."""
    return not _down_until


def _emit(online: bool) -> None:
    for listener in list(_listeners):
        try:
            listener(online)
        except Exception as exc:  # noqa: BLE001
            print(f"  [LLM]: fallback listener failed ({exc})")


def _notify(kind: str, detail: str) -> None:
    if _notifier is None:
        return
    try:
        _notifier(kind, detail)
    except Exception as exc:  # noqa: BLE001
        print(f"  [LLM]: fallback notifier failed ({exc})")


def classify(exc: BaseException) -> Optional[str]:
    """The failure kind for ``exc``, or None if it isn't a provider failure."""
    if isinstance(exc, LLMRefusalError):
        return "refusal"
    if isinstance(exc, LLMUnavailableError):
        return "unavailable"
    try:
        import anthropic
    except ImportError:
        return None
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return "network"
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return "unavailable"
    if isinstance(exc, anthropic.RateLimitError):
        return "server"
    if isinstance(exc, anthropic.APIStatusError):
        return "server" if exc.status_code >= 500 else "error"
    if isinstance(exc, anthropic.APIError):
        return "error"
    return None


def _mark_down(kind: str, detail: str) -> None:
    """Skip Claude for a while and tell the user, once per outage."""
    global _down_until, _down_kind
    with _lock:
        was_online = not _down_until
        _down_until = time.monotonic() + config.CLAUDE_RETRY_AFTER_SEC
        _down_kind = kind
    print(f"  [LLM]: Claude unavailable ({kind}: {detail}); using local for "
          f"{config.CLAUDE_RETRY_AFTER_SEC:.0f}s")
    if was_online:
        _notify(kind, detail)
        _emit(False)


def _should_try() -> bool:
    """True if Claude should be tried now.

    When a pause after a network failure ends, retry only if there is internet;
    otherwise the pause is extended.
    """
    global _down_until
    if not _down_until:
        return True
    if time.monotonic() < _down_until:
        return False
    if _down_kind == "network":
        from tools.connectivity import check_internet

        if not check_internet(timeout=1.0).get("ok"):
            with _lock:
                _down_until = time.monotonic() + config.CLAUDE_RETRY_AFTER_SEC
            return False
    return True


def _succeeded() -> None:
    """A Claude call worked: end any outage."""
    global _down_until, _down_kind
    with _lock:
        recovered = bool(_down_until)
        _down_until = 0.0
        _down_kind = ""
    if recovered:
        print("  [LLM]: Claude is back")
        _emit(True)


def _handle(exc: BaseException, model: str) -> str:
    """Log and react to a Claude failure; return its kind. Re-raises others."""
    kind = classify(exc)
    if kind is None:
        raise exc
    detail = f"{type(exc).__name__}: {exc}"
    if kind in ("unavailable", "network", "server"):
        _mark_down(kind, detail)
    else:
        print(f"  [LLM]: {model} failed ({detail}); answering locally")
        _notify(kind, detail)
    return kind


def chat(
    primary,
    local,
    local_model: str,
    messages: List[Dict[str, Any]],
    *,
    model: str,
    **kwargs: Any,
) -> ChatResult:
    if _should_try():
        try:
            result = primary.chat(messages, model=model, **kwargs)
        except Exception as exc:  # noqa: BLE001
            _handle(exc, model)
        else:
            _succeeded()
            refused = result.stop_reason == "refusal" and not (
                result.content.strip() or result.tool_calls
            )
            if not refused:
                return result
            _handle(LLMRefusalError(f"{model} declined the request"), model)
    return local.chat(messages, model=local_model, **kwargs)


def stream(
    primary,
    local,
    local_model: str,
    messages: List[Dict[str, Any]],
    *,
    model: str,
    **kwargs: Any,
) -> Iterator[str]:
    if _should_try():
        spoke = False
        try:
            with contextlib.closing(primary.stream(messages, model=model, **kwargs)) as chunks:
                for chunk in chunks:
                    spoke = True
                    yield chunk
            _succeeded()
            return
        except Exception as exc:  # noqa: BLE001
            _handle(exc, model)
            if spoke:
                # Part of the reply was already spoken: don't start over.
                return
    yield from local.stream(messages, model=local_model, **kwargs)


def reset() -> None:
    """Forget any outage (used by tests and when the user switches provider)."""
    global _down_until, _down_kind
    with _lock:
        _down_until = 0.0
        _down_kind = ""
