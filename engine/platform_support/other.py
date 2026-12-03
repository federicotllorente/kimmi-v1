"""Linux and other systems: launching only (no window focus yet).

The clipboard works through ``pyperclip`` (needs xclip, xsel or wl-clipboard).
"""
from __future__ import annotations

import shutil
from typing import List, Optional, Tuple

NAME = "other"
UNSUPPORTED_TOOLS = frozenset({"focus_window"})

_CANDIDATES = {
    "vscode": ("code",),
    "cursor": ("cursor",),
    "browser": ("google-chrome", "chromium", "firefox", "brave"),
    "terminal": ("x-terminal-emulator", "gnome-terminal"),
}


def launch_command(app_id: str, custom: Optional[str] = None) -> Optional[List[str]]:
    if custom:
        return [custom]
    for name in _CANDIDATES.get(app_id, ()):
        which = shutil.which(name)
        if which:
            return [which]
    return None


def launch_argv(base: List[str], flags: List[str], target: str) -> List[str]:
    return list(base) + list(flags) + ([target] if target else [])


def focus_window(app, title_substring: str) -> str:
    return "focus_window aún no está implementado en este sistema."


_NO_BACKEND = "No hay backend de portapapeles. Instala pyperclip: pip install pyperclip"


def get_clipboard() -> Tuple[Optional[str], Optional[str]]:
    return None, _NO_BACKEND


def set_clipboard(text: str) -> Optional[str]:
    return _NO_BACKEND
