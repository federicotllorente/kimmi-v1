"""Read or write text on the system clipboard.

Actions: read | write | append | clear | history.
Preference: pyperclip (in requirements.txt); without it, the OS fallback in
platform_support (Win32 through ctypes on Windows, pbcopy/pbpaste on macOS).
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import platform_support
from tools.common import truncate

MAX_READ_CHARS = 2000
MAX_WRITE_BYTES = 50 * 1024
HISTORY_SIZE = 5
HISTORY_ENTRY_CHARS = 200

_HISTORY: Deque[str] = deque(maxlen=HISTORY_SIZE)
_ALLOWED = ("read", "write", "append", "clear", "history")


def manage_clipboard(action: str, text: str = "") -> str:
    """Manage the clipboard (I/O only; it doesn't inject keystrokes)."""
    action = (action or "").strip().lower()
    if action not in _ALLOWED:
        return f"Acción no válida. Usa: {', '.join(_ALLOWED)}."

    if action == "history":
        if not _HISTORY:
            return "Historial de portapapeles vacío."
        lines = []
        for i, item in enumerate(reversed(_HISTORY), start=1):
            lines.append(f"{i}. {truncate(item, HISTORY_ENTRY_CHARS)}")
        return "Historial reciente:\n" + "\n".join(lines)

    if action == "clear":
        err = _set_clipboard("")
        if err:
            return err
        return "Portapapeles vaciado."

    if action == "read":
        content, err = _get_clipboard()
        if err:
            return err
        if content is None or content == "":
            return "El portapapeles está vacío o no contiene texto."
        return truncate(content, MAX_READ_CHARS)

    # write | append
    if text is None:
        return "Debes indicar el texto."

    payload_text = text
    if action == "append":
        current, err = _get_clipboard()
        if err:
            return err
        current = current or ""
        payload_text = current + text

    payload = payload_text.encode("utf-8")
    if len(payload) > MAX_WRITE_BYTES:
        return f"Texto demasiado grande (máximo {MAX_WRITE_BYTES} bytes)."

    err = _set_clipboard(payload_text)
    if err:
        return err

    _HISTORY.append(payload_text)
    verb = "añadido" if action == "append" else "actualizado"
    return f"Portapapeles {verb} ({len(payload)} bytes)."


def _set_clipboard(text: str) -> Optional[str]:
    try:
        import pyperclip

        pyperclip.copy(text)
        return None
    except ImportError:
        pass
    except Exception as e:
        return f"No se pudo escribir el portapapeles (pyperclip): {e}"

    return platform_support.set_clipboard(text)


def _get_clipboard() -> tuple:
    try:
        import pyperclip

        return pyperclip.paste(), None
    except ImportError:
        pass
    except Exception as e:
        return None, f"No se pudo leer el portapapeles (pyperclip): {e}"

    return platform_support.get_clipboard()
