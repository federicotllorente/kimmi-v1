"""Focus a window of an allowlisted app that is already open.

The OS-specific part lives in platform_support:
- Windows: ctypes EnumWindows / SetForegroundWindow.
- macOS: osascript (activate; by title through System Events, which needs the
  Accessibility permission).
- Linux: not implemented; the tool is hidden from the LLM there.
"""
from __future__ import annotations

from typing import Optional

import platform_support

from tools.app_allowlist import AppEntry, get_app, list_allowed_app_ids


def focus_window(app_id: str = "", title_substring: str = "") -> str:
    """Focus the first window matching app_id and/or title_substring."""
    app_id = (app_id or "").strip().lower()
    title_substring = (title_substring or "").strip()

    if not app_id and not title_substring:
        return "Indica app_id (vscode, cursor, browser, terminal) o title_substring."

    app: Optional[AppEntry] = None
    if app_id:
        app = get_app(app_id)
        if app is None:
            allowed = ", ".join(list_allowed_app_ids())
            return f"App no permitida. Usa una de: {allowed}."

    return platform_support.focus_window(app, title_substring)
