"""OS-specific code behind launch_app, focus_window and the clipboard (ROADMAP_3 §9).

The tools call these functions instead of ``ctypes`` or ``osascript``; the
module for the current OS is picked once at import:

- ``windows.py``: Win32 through ``ctypes`` (EnumWindows, clipboard), ``.exe`` paths.
- ``macos.py``: ``open -a`` to launch, ``osascript`` to focus, ``pbcopy``/``pbpaste``.
- ``other.py``: Linux and the rest; launching only.

Every module exposes the same names:

``NAME``
    Short OS name for logs.
``UNSUPPORTED_TOOLS``
    Tool names with no implementation here; ``tools/registry.py`` leaves them
    out of the schema sent to the LLM.
``launch_command(app_id, custom)``
    Base argv to start an allowlisted app, or None if it isn't installed.
    ``custom`` is the ``KIMMI_<APP>_PATH`` override, if set.
``launch_argv(base, flags, target)``
    Full argv: base command, browser profile flags, then a folder or URL.
``focus_window(app, title_substring)``
    Bring a window of an allowlisted app forward; returns a message.
``get_clipboard()`` / ``set_clipboard(text)``
    Fallback clipboard when ``pyperclip`` isn't installed:
    ``(text, error)`` and ``error`` (None when it worked).
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    from platform_support import windows as current
elif sys.platform == "darwin":
    from platform_support import macos as current
else:
    from platform_support import other as current

NAME = current.NAME
UNSUPPORTED_TOOLS = current.UNSUPPORTED_TOOLS
launch_command = current.launch_command
launch_argv = current.launch_argv
focus_window = current.focus_window
get_clipboard = current.get_clipboard
set_clipboard = current.set_clipboard

__all__ = [
    "NAME",
    "UNSUPPORTED_TOOLS",
    "current",
    "focus_window",
    "get_clipboard",
    "launch_argv",
    "launch_command",
    "set_clipboard",
]
