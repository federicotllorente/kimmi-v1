"""Shared application allowlist for launch_app / focus_window.

Paths can be overridden with environment variables (LAUNCH_PATH_ENV). How each
app is found, launched and focused on each OS lives in platform_support.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import platform_support


@dataclass(frozen=True)
class AppEntry:
    """An allowlisted app."""

    id: str
    display_name: str
    # Windows process names (without .exe) used to focus windows.
    # macOS names and bundle ids: platform_support/macos.py (MAC_APPS).
    process_names: tuple
    # Typical title substrings (focus fallback).
    title_hints: tuple
    # If True, `path` may be a project folder.
    accepts_path: bool = False
    # If True, `path` may be an http(s) URL.
    accepts_url: bool = False


# Fixed catalog: only these apps can be launched or focused.
APP_CATALOG: Dict[str, AppEntry] = {
    "vscode": AppEntry(
        id="vscode",
        display_name="VS Code",
        process_names=("Code", "code"),
        title_hints=("Visual Studio Code",),
        accepts_path=True,
    ),
    "cursor": AppEntry(
        id="cursor",
        display_name="Cursor",
        process_names=("Cursor", "cursor"),
        title_hints=("Cursor",),
        accepts_path=True,
    ),
    "browser": AppEntry(
        id="browser",
        display_name="Navegador",
        process_names=("msedge", "chrome", "firefox", "brave"),
        title_hints=("Microsoft Edge", "Google Chrome", "Mozilla Firefox", "Brave"),
        accepts_url=True,
    ),
    "terminal": AppEntry(
        id="terminal",
        display_name="Terminal",
        process_names=("WindowsTerminal", "wt", "powershell", "pwsh", "cmd"),
        title_hints=("Windows Terminal", "PowerShell", "Command Prompt"),
        accepts_path=True,
    ),
}


# Workspace aliases: short key → path. Env KIMMI_WORKSPACE_<ALIAS> takes priority.
# Example: KIMMI_WORKSPACE_ASSISTANT=C:\Users\...\ai-assistant-test
WORKSPACE_ALIASES: Dict[str, str] = {
    "assistant": os.path.realpath("."),
}


def list_allowed_app_ids() -> List[str]:
    return sorted(APP_CATALOG.keys())


def get_app(app_id: str) -> Optional[AppEntry]:
    if not app_id:
        return None
    return APP_CATALOG.get(app_id.strip().lower())


def resolve_workspace_alias(name: str) -> Optional[str]:
    """Resolve a workspace alias to an absolute path, or None if it doesn't exist."""
    if not name:
        return None
    key = name.strip().lower()
    env_key = "KIMMI_WORKSPACE_" + re.sub(r"[^A-Za-z0-9]+", "_", key).upper()
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return os.path.abspath(os.path.expanduser(env_val))
    mapped = WORKSPACE_ALIASES.get(key)
    if mapped:
        return os.path.abspath(os.path.expanduser(mapped))
    return None


def browser_profile_args(profile: str) -> List[str]:
    """Allowlisted browser profile flags (default|work). Chromium browsers only."""
    profile = (profile or "default").strip().lower()
    if profile in ("", "default"):
        return []
    if profile == "work":
        directory = (
            os.environ.get("KIMMI_BROWSER_PROFILE_WORK", "").strip()
            or "Profile 1"
        )
        return [f"--profile-directory={directory}"]
    return []


# Per-app executable override (an .app name or bundle is fine on macOS).
LAUNCH_PATH_ENV: Dict[str, str] = {
    "vscode": "KIMMI_VSCODE_PATH",
    "cursor": "KIMMI_CURSOR_PATH",
    "browser": "KIMMI_BROWSER_PATH",
    "terminal": "KIMMI_TERMINAL_PATH",
}


def resolve_launch_command(app_id: str) -> Optional[List[str]]:
    """Return the base argv to launch the app, or None if the executable isn't found.

    The per-OS lookup lives in platform_support (Windows paths, `open -a` on macOS).
    """
    app = get_app(app_id)
    if app is None:
        return None
    custom = os.environ.get(LAUNCH_PATH_ENV.get(app.id, ""), "").strip() or None
    return platform_support.launch_command(app.id, custom)
