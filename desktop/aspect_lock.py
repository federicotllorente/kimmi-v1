"""Keep a window's proportions while the user resizes it.

Windows: while an edge is dragged, Windows sends WM_SIZING with the rectangle
the window is about to take. Fixing that rectangle in place keeps the inner
(client) area at a fixed width/height ratio, so the content scales without
being squashed. The same idea is used in robot-vision/aspect_window.py.

macOS: NSWindow does it natively through ``contentAspectRatio``, set once
through the Objective-C runtime with ctypes (no pyobjc needed); see
``lock_aspect_macos``.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import sys
from ctypes import wintypes

WM_SIZING = 0x0214

# Which edge or corner is being dragged (wParam of WM_SIZING)
WMSZ_LEFT, WMSZ_RIGHT, WMSZ_TOP = 1, 2, 3
WMSZ_TOPLEFT, WMSZ_TOPRIGHT, WMSZ_BOTTOM = 4, 5, 6
WMSZ_BOTTOMLEFT, WMSZ_BOTTOMRIGHT = 7, 8

if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]


def _border(hwnd: int) -> tuple[int, int]:
    """Title bar + borders = outer size minus inner (client) size."""
    outer, inner = wintypes.RECT(), wintypes.RECT()
    _user32.GetWindowRect(hwnd, ctypes.byref(outer))
    _user32.GetClientRect(hwnd, ctypes.byref(inner))
    return (
        (outer.right - outer.left) - (inner.right - inner.left),
        (outer.bottom - outer.top) - (inner.bottom - inner.top),
    )


def handle_sizing(message_address: int, aspect: float, min_width: int) -> bool:
    """Call from QWidget.nativeEvent. True if it was a WM_SIZING it fixed.

    The window handle is read from the message itself: calling
    QWidget.winId() inside nativeEvent can create the native window, which
    sends more messages to nativeEvent, recursing until it crashes.
    """
    if sys.platform != "win32":
        return False

    msg = wintypes.MSG.from_address(message_address)
    if msg.message != WM_SIZING:
        return False

    edge = msg.wParam
    rect = wintypes.RECT.from_address(msg.lParam)
    border_w, border_h = _border(msg.hWnd)

    if edge in (WMSZ_TOP, WMSZ_BOTTOM):
        # Dragging top/bottom: the height decides, the width follows
        inner_h = max(rect.bottom - rect.top - border_h, int(min_width / aspect))
        inner_w = int(inner_h * aspect)
    else:
        # Sides and corners: the width decides, the height follows
        inner_w = max(rect.right - rect.left - border_w, min_width)
        inner_h = int(inner_w / aspect)

    # Move only the edges being dragged; the opposite ones stay put
    if edge in (WMSZ_LEFT, WMSZ_TOPLEFT, WMSZ_BOTTOMLEFT):
        rect.left = rect.right - inner_w - border_w
    else:
        rect.right = rect.left + inner_w + border_w

    if edge in (WMSZ_TOP, WMSZ_TOPLEFT, WMSZ_TOPRIGHT):
        rect.top = rect.bottom - inner_h - border_h
    else:
        rect.bottom = rect.top + inner_h + border_h

    return True


class _NSSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


def lock_aspect_macos(widget, aspect: float) -> bool:
    """Set NSWindow.contentAspectRatio for a shown top-level QWidget.

    On macOS, QWidget.winId() is the NSView; its window is the NSWindow that
    the user resizes. True if the ratio was set.
    """
    if sys.platform != "darwin":
        return False
    path = ctypes.util.find_library("objc")
    if not path:
        return False
    objc = ctypes.cdll.LoadLibrary(path)
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value

    # objc_msgSend takes the method's own signature, so one prototype per use
    get_object = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
    set_size = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, _NSSize)(address)

    view = int(widget.winId())
    window = get_object(view, objc.sel_registerName(b"window")) if view else None
    if not window:
        return False
    set_size(window, objc.sel_registerName(b"setContentAspectRatio:"), _NSSize(aspect, 1.0))
    return True


def content_aspect_ratio_macos(widget) -> tuple[float, float] | None:
    """The NSWindow's contentAspectRatio (for checks), or None."""
    if sys.platform != "darwin":
        return None
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    get_object = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
    get_size = ctypes.CFUNCTYPE(_NSSize, ctypes.c_void_p, ctypes.c_void_p)(address)
    window = get_object(int(widget.winId()), objc.sel_registerName(b"window"))
    if not window:
        return None
    size = get_size(window, objc.sel_registerName(b"contentAspectRatio"))
    return size.width, size.height
