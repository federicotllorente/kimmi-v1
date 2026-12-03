"""macOS: ``open -a`` to launch, ``osascript`` to focus, ``pbcopy``/``pbpaste``.

Apps are found by name through Launch Services (``open -Ra``), so they work
from /Applications, ~/Applications or anywhere else Spotlight knows about.

Focusing an app (``tell application id … to activate``) needs no permission.
Focusing a window by its title goes through System Events, which needs the
**Accessibility** permission for the app that runs Kimmi (Terminal, iTerm or
Python) and, the first time, the Automation prompt for System Events.
"""
from __future__ import annotations

import os
import subprocess
from typing import Dict, List, Optional, Tuple

NAME = "macos"
UNSUPPORTED_TOOLS = frozenset()

# app_id -> (app name, bundle id), in order of preference
MAC_APPS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "vscode": (("Visual Studio Code", "com.microsoft.VSCode"),),
    "cursor": (("Cursor", "com.todesktop.230313mzl4w4u92"),),
    "browser": (
        ("Google Chrome", "com.google.Chrome"),
        ("Brave Browser", "com.brave.Browser"),
        ("Microsoft Edge", "com.microsoft.edgemac"),
        ("Firefox", "org.mozilla.firefox"),
        ("Safari", "com.apple.Safari"),
    ),
    "terminal": (
        ("iTerm", "com.googlecode.iterm2"),
        ("Terminal", "com.apple.Terminal"),
    ),
}

# Browsers that understand --profile-directory
_CHROMIUM = {"Google Chrome", "Brave Browser", "Microsoft Edge", "Chromium"}

_OSASCRIPT_TIMEOUT = 5.0


def _app_installed(name: str) -> bool:
    """True if Launch Services can find an app by this name (doesn't open it)."""
    try:
        done = subprocess.run(
            ["open", "-Ra", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_OSASCRIPT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def launch_command(app_id: str, custom: Optional[str] = None) -> Optional[List[str]]:
    """``open -a <App>`` for the first installed app; the override wins.

    ``KIMMI_<APP>_PATH`` may be an app name or ``.app`` bundle (launched with
    ``open -a``) or a plain executable (run as is).
    """
    if custom:
        expanded = os.path.expanduser(custom)
        if expanded.rstrip("/").endswith(".app") or not os.path.isfile(expanded):
            return ["open", "-a", expanded]
        return [expanded]
    for name, _bundle in MAC_APPS.get(app_id, ()):
        if _app_installed(name):
            return ["open", "-a", name]
    return None


def launch_argv(base: List[str], flags: List[str], target: str) -> List[str]:
    """Build the argv; ``open -a`` passes flags to the app only after ``--args``."""
    if base[:2] != ["open", "-a"]:
        return list(base) + list(flags) + ([target] if target else [])

    app = base[2]
    app_name = os.path.basename(app.rstrip("/"))
    if app_name.endswith(".app"):
        app_name = app_name[:-4]
    if flags and app_name not in _CHROMIUM:
        flags = []  # profiles are a Chromium flag; Safari/Firefox ignore them
    if not flags:
        # A folder or URL given to `open -a` opens in that app.
        return ["open", "-a", app] + ([target] if target else [])
    # -n: a new instance even if it's running, or the flags would be dropped.
    # Chrome hands the window over to the running instance.
    return ["open", "-na", app, "--args"] + list(flags) + ([target] if target else [])


# --- focus -------------------------------------------------------------------

_PERMISSION_HELP = (
    "Para enfocar ventanas por título, Kimmi necesita el permiso de Accesibilidad: "
    "Ajustes del Sistema → Privacidad y seguridad → Accesibilidad, y activá la app "
    "que ejecuta Kimmi (Terminal, iTerm o Python)."
)
_AUTOMATION_HELP = (
    "macOS no permite que Kimmi controle System Events: Ajustes del Sistema → "
    "Privacidad y seguridad → Automatización, y activá System Events para la app "
    "que ejecuta Kimmi."
)

# Raise the first window whose title contains argv item 1, among the processes
# whose bundle id is in argv items 2..n. Returns its title, or "".
_RAISE_BY_TITLE = """
on run argv
    set needle to item 1 of argv
    set bundleIds to rest of argv
    tell application "System Events"
        repeat with proc in (every application process whose background only is false)
            set procId to ""
            try
                set procId to bundle identifier of proc
            end try
            if bundleIds contains procId then
                repeat with win in (every window of proc)
                    set winName to ""
                    try
                        set winName to name of win
                    end try
                    if winName is not missing value and winName contains needle then
                        perform action "AXRaise" of win
                        set frontmost of proc to true
                        return winName
                    end if
                end repeat
            end if
        end repeat
    end tell
    return ""
end run
"""

_IS_RUNNING = """
on run argv
    try
        return application id (item 1 of argv) is running
    on error
        return false
    end try
end run
"""


def _osascript(script: str, *args: str) -> Tuple[int, str, str]:
    try:
        done = subprocess.run(
            ["osascript", "-e", script, *args],
            capture_output=True,
            text=True,
            timeout=_OSASCRIPT_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return 1, "", "timeout"
    except OSError as exc:
        return 1, "", str(exc)
    return done.returncode, done.stdout.strip(), done.stderr.strip()


def _permission_message(stderr: str) -> Optional[str]:
    if "-25211" in stderr or "-1719" in stderr or "assistive access" in stderr:
        return _PERMISSION_HELP
    if "-1743" in stderr or "Not authorized to send Apple events" in stderr:
        return _AUTOMATION_HELP
    return None


def _is_running(bundle_id: str) -> bool:
    code, out, _err = _osascript(_IS_RUNNING, bundle_id)
    return code == 0 and out == "true"


def focus_window(app, title_substring: str) -> str:
    """Activate a running allowlisted app, or raise one of its windows by title."""
    if app is not None:
        apps = MAC_APPS.get(app.id, ())
    else:
        apps = tuple(entry for entries in MAC_APPS.values() for entry in entries)

    if title_substring:
        bundle_ids = [bundle for _name, bundle in apps]
        code, out, err = _osascript(_RAISE_BY_TITLE, title_substring, *bundle_ids)
        if code != 0:
            return _permission_message(err) or f"No se pudo enfocar la ventana: {err}"
        if out:
            return f"Ventana enfocada: {out}"
        label = app.display_name if app else f"título '{title_substring}'"
        return f"No hay ventana abierta coincidente para {label}."

    for name, bundle in apps:
        if not _is_running(bundle):
            continue
        code, _out, err = _osascript(f'tell application id "{bundle}" to activate')
        if code != 0:
            return _permission_message(err) or f"No se pudo enfocar {name}: {err}"
        return f"Ventana enfocada: {name}"
    return f"No hay ventana abierta coincidente para {app.display_name}."


# --- clipboard ---------------------------------------------------------------

# pbcopy/pbpaste pick the text encoding from the locale; force UTF-8.
_UTF8_ENV = {**os.environ, "LANG": "en_US.UTF-8", "LC_CTYPE": "UTF-8"}


def get_clipboard() -> Tuple[Optional[str], Optional[str]]:
    try:
        done = subprocess.run(
            ["pbpaste"], capture_output=True, env=_UTF8_ENV, timeout=_OSASCRIPT_TIMEOUT
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"No se pudo leer el portapapeles (pbpaste): {exc}"
    if done.returncode != 0:
        return None, "No se pudo leer el portapapeles (pbpaste)."
    return done.stdout.decode("utf-8", errors="replace"), None


def set_clipboard(text: str) -> Optional[str]:
    try:
        done = subprocess.run(
            ["pbcopy"],
            input=text.encode("utf-8"),
            env=_UTF8_ENV,
            timeout=_OSASCRIPT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"No se pudo escribir el portapapeles (pbcopy): {exc}"
    if done.returncode != 0:
        return "No se pudo escribir el portapapeles (pbcopy)."
    return None
