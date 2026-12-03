"""Windows: Win32 through ctypes, and the usual install paths.

Moved here from tools/focus_window.py, tools/manage_clipboard.py and
tools/app_allowlist.py without changing behavior.
"""
from __future__ import annotations

import os
import shutil
import time
from typing import List, Optional, Tuple

NAME = "windows"
UNSUPPORTED_TOOLS = frozenset()


def launch_command(app_id: str, custom: Optional[str] = None) -> Optional[List[str]]:
    """Base argv for an allowlisted app: the override, PATH, then install paths."""
    if custom:
        return [custom]

    if app_id == "vscode":
        which = shutil.which("code")
        if which:
            return [which]
        candidates = [
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"),
            r"C:\Program Files\Microsoft VS Code\Code.exe",
        ]
        for path in candidates:
            if os.path.isfile(path):
                return [path]
        return None

    if app_id == "cursor":
        which = shutil.which("cursor")
        if which:
            return [which]
        candidates = [
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\cursor\Cursor.exe"),
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Cursor\Cursor.exe"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return [path]
        return None

    if app_id == "browser":
        for name in ("msedge", "chrome", "firefox", "brave"):
            which = shutil.which(name)
            if which:
                return [which]
        edge = os.path.expandvars(
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
        )
        if not os.path.isfile(edge):
            edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        if os.path.isfile(edge):
            return [edge]
        chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        if os.path.isfile(chrome):
            return [chrome]
        return None

    if app_id == "terminal":
        wt = shutil.which("wt")
        if wt:
            return [wt]
        wt_path = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WindowsApps\wt.exe")
        if os.path.isfile(wt_path):
            return [wt_path]
        # Reasonable fallback on Windows.
        return ["powershell"]

    return None


def launch_argv(base: List[str], flags: List[str], target: str) -> List[str]:
    return list(base) + list(flags) + ([target] if target else [])


def focus_window(app, title_substring: str) -> str:
    """EnumWindows over visible windows; focus the first allowlisted match."""
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return "ctypes no disponible; no se puede enfocar ventanas."

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    EnumWindows = user32.EnumWindows
    EnumWindowsProc = ctypes.WINFUNCTYPE(
        ctypes.c_bool, wintypes.HWND, wintypes.LPARAM
    )
    IsWindowVisible = user32.IsWindowVisible
    GetWindowTextW = user32.GetWindowTextW
    GetWindowTextLengthW = user32.GetWindowTextLengthW
    GetWindowThreadProcessId = user32.GetWindowThreadProcessId
    ShowWindow = user32.ShowWindow
    SetForegroundWindow = user32.SetForegroundWindow
    BringWindowToTop = user32.BringWindowToTop
    AllowSetForegroundWindow = getattr(user32, "AllowSetForegroundWindow", None)

    OpenProcess = kernel32.OpenProcess
    CloseHandle = kernel32.CloseHandle
    QueryFullProcessImageNameW = getattr(kernel32, "QueryFullProcessImageNameW", None)

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    SW_RESTORE = 9
    ASFW_ANY = -1

    matches: List[Tuple[int, str]] = []

    def _window_title(hwnd: int) -> str:
        length = GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        GetWindowTextW(hwnd, buf, length + 1)
        return buf.value

    def _process_basename(hwnd: int) -> str:
        pid = wintypes.DWORD()
        GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not handle:
            return ""
        try:
            if QueryFullProcessImageNameW is None:
                return ""
            size = wintypes.DWORD(260)
            buf = ctypes.create_unicode_buffer(260)
            if QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                path = buf.value
                return path.rsplit("\\", 1)[-1].rsplit(".", 1)[0]
            return ""
        finally:
            CloseHandle(handle)

    def _callback(hwnd, _lparam):
        if not IsWindowVisible(hwnd):
            return True
        title = _window_title(hwnd)
        if not title:
            return True

        if title_substring and title_substring.lower() not in title.lower():
            return True

        if app is not None:
            proc = _process_basename(hwnd)
            allowed_procs = {p.lower() for p in app.process_names}
            title_ok = any(h.lower() in title.lower() for h in app.title_hints)
            proc_ok = proc.lower() in allowed_procs if proc else False
            # If there is a title_substring we already filtered above; still require an allowlisted app.
            if not (proc_ok or title_ok):
                return True
        else:
            # No app_id: title_substring only, but it must map to some allowlisted app.
            from tools.app_allowlist import APP_CATALOG

            allowed = False
            for entry in APP_CATALOG.values():
                proc = _process_basename(hwnd)
                if proc.lower() in {p.lower() for p in entry.process_names}:
                    allowed = True
                    break
                if any(h.lower() in title.lower() for h in entry.title_hints):
                    allowed = True
                    break
            if not allowed:
                return True

        matches.append((int(hwnd), title))
        return True

    EnumWindows(EnumWindowsProc(_callback), 0)

    if not matches:
        label = app.display_name if app else f"título '{title_substring}'"
        return f"No hay ventana abierta coincidente para {label}."

    hwnd, title = matches[0]
    try:
        if AllowSetForegroundWindow is not None:
            AllowSetForegroundWindow(ASFW_ANY)
        ShowWindow(hwnd, SW_RESTORE)
        BringWindowToTop(hwnd)
        SetForegroundWindow(hwnd)
    except Exception as e:
        return f"No se pudo enfocar la ventana: {e}"

    return f"Ventana enfocada: {title}"


def set_clipboard(text: str) -> Optional[str]:
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.restype = wintypes.BOOL

        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002

        opened = False
        for _ in range(5):
            if user32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.05)
        if not opened:
            return "No se pudo abrir el portapapeles."
        try:
            user32.EmptyClipboard()
            data = text.encode("utf-16-le") + b"\x00\x00"
            handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            if not handle:
                return "GlobalAlloc falló."
            locked = kernel32.GlobalLock(handle)
            if not locked:
                kernel32.GlobalFree(handle)
                return "GlobalLock falló."
            ctypes.memmove(locked, data, len(data))
            kernel32.GlobalUnlock(handle)
            if not user32.SetClipboardData(CF_UNICODETEXT, handle):
                kernel32.GlobalFree(handle)
                return "SetClipboardData falló."
        finally:
            user32.CloseClipboard()
        return None
    except Exception as e:
        return f"Error Win32 clipboard (write): {e}"


def get_clipboard() -> tuple:
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.restype = wintypes.BOOL

        CF_UNICODETEXT = 13

        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None, None

        opened = False
        for _ in range(5):
            if user32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.05)
        if not opened:
            return None, "No se pudo abrir el portapapeles."
        try:
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if not handle:
                return None, None
            locked = kernel32.GlobalLock(handle)
            if not locked:
                return None, "GlobalLock falló al leer el portapapeles."
            try:
                text = ctypes.wstring_at(locked)
            finally:
                kernel32.GlobalUnlock(handle)
            return text, None
        finally:
            user32.CloseClipboard()
    except Exception as e:
        return None, f"Error Win32 clipboard (read): {e}"
