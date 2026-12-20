"""
Grab a BlueStacks, LDPlayer or MEmu screen straight from its Windows window (~50 ms) instead of over ADB (~250+ ms).

Uses PrintWindow(PW_RENDERFULLCONTENT), which works while the window is covered by other
windows but not while it is minimized; callers fall back to ADB when this returns None.
MEmu runs elevated, so PrintWindow is denied there: then Windows Graphics Capture (pip windows-capture,
the API OBS uses) streams the window, covered or not, ~1 ms per read; without that package, the window's
on-screen pixels are copied from the desktop, which only works while it is visible and not covered.
"""

import atexit
import ctypes
import sys
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

if sys.platform == "win32":
    from ctypes import wintypes as W

    _u, _g = ctypes.windll.user32, ctypes.windll.gdi32
    _V = ctypes.c_void_p
    for _fn, _res, _args in [
        (_u.GetDC, _V, [_V]), (_u.GetAncestor, _V, [_V, W.UINT]), (_u.WindowFromPoint, _V, [W.POINT]),
        (_u.ClientToScreen, W.BOOL, [_V, ctypes.POINTER(W.POINT)]),
        (_g.BitBlt, W.BOOL, [_V, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _V, ctypes.c_int, ctypes.c_int, W.DWORD]),
        (_u.IsIconic, W.BOOL, [_V]), (_u.GetClientRect, W.BOOL, [_V, ctypes.POINTER(W.RECT)]),
        (_u.GetWindowDC, _V, [_V]), (_u.ReleaseDC, ctypes.c_int, [_V, _V]), (_u.PrintWindow, W.BOOL, [_V, _V, W.UINT]),
        (_g.CreateCompatibleDC, _V, [_V]), (_g.CreateCompatibleBitmap, _V, [_V, ctypes.c_int, ctypes.c_int]),
        (_g.SelectObject, _V, [_V, _V]), (_g.DeleteObject, W.BOOL, [_V]), (_g.DeleteDC, W.BOOL, [_V]),
        (_g.GetDIBits, ctypes.c_int, [_V, _V, W.UINT, W.UINT, _V, _V, W.UINT]),
    ]:
        _fn.restype, _fn.argtypes = _res, _args
    try:  # real pixels on scaled displays
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass

    class _BMI(ctypes.Structure):
        _fields_ = [("biSize", W.DWORD), ("biWidth", W.LONG), ("biHeight", W.LONG), ("biPlanes", W.WORD),
                    ("biBitCount", W.WORD), ("biCompression", W.DWORD), ("biSizeImage", W.DWORD),
                    ("biXPelsPerMeter", W.LONG), ("biYPelsPerMeter", W.LONG), ("biClrUsed", W.DWORD),
                    ("biClrImportant", W.DWORD)]


def _find_child(parent, class_name: str):
    """First descendant window (any depth) with the given class name."""
    found = []

    @ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    def visit(h, _):
        name = ctypes.create_unicode_buffer(64)
        _u.GetClassNameW(h, name, 64)
        if name.value == class_name:
            found.append(h)
            return False
        return True

    _u.EnumChildWindows(parent, visit, 0)
    return found[0] if found else None


def _find_top(title: str, child_class: str):
    """(top, child) for the visible top-level window titled `title` that holds a `child_class` child.

    FindWindow by title alone is not enough: MEmu has several hidden Qt windows titled "MEmu"."""
    found = []

    @ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    def visit(h, _):
        name = ctypes.create_unicode_buffer(256)
        _u.GetWindowTextW(h, name, 256)
        if name.value == title and _u.IsWindowVisible(h):
            child = _find_child(h, child_class)
            if child:
                found.append((h, child))
                return False
        return True

    _u.EnumWindows(visit, 0)
    return found[0] if found else (None, None)


def _copy_from_screen(hwnd, top, mdc, w: int, h: int) -> bool:
    """BitBlt the window's on-screen pixels into mdc; False if another window covers its centre."""
    p = W.POINT(0, 0)
    _u.ClientToScreen(hwnd, ctypes.byref(p))
    if _u.GetAncestor(_u.WindowFromPoint(W.POINT(p.x + w // 2, p.y + h // 2)), 2) != top:  # 2 = GA_ROOT
        return False
    sdc = _u.GetDC(None)
    try:
        return bool(_g.BitBlt(mdc, 0, 0, w, h, sdc, p.x, p.y, 0x00CC0020))  # SRCCOPY
    finally:
        _u.ReleaseDC(None, sdc)


def _gdi_grab(hwnd, top, w: int, h: int, from_screen: bool) -> Optional[np.ndarray]:
    """BGRA pixels of the child via PrintWindow, or copied off the desktop when from_screen."""
    hdc = _u.GetWindowDC(hwnd)
    mdc = _g.CreateCompatibleDC(hdc)
    bmp = _g.CreateCompatibleBitmap(hdc, w, h)
    try:
        _g.SelectObject(mdc, bmp)
        # 2 = PW_RENDERFULLCONTENT, needed for GPU-drawn windows
        ok = _copy_from_screen(hwnd, top, mdc, w, h) if from_screen else _u.PrintWindow(hwnd, mdc, 2)
        if not ok:
            return None
        buf = np.empty((h, w, 4), np.uint8)
        bmi = _BMI(ctypes.sizeof(_BMI), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)  # negative height = top-down rows
        if _g.GetDIBits(mdc, bmp, 0, h, buf.ctypes.data, ctypes.byref(bmi), 0) != h:
            return None
        return buf
    finally:
        _g.DeleteObject(bmp)
        _g.DeleteDC(mdc)
        _u.ReleaseDC(hwnd, hdc)


_wgc: Dict[int, Dict[str, Any]] = {}  # top hwnd -> {"frame": latest BGRA copy, "ctl": CaptureControl}


def _wgc_grab(top, hwnd, w: int, h: int) -> Optional[np.ndarray]:
    """Child's pixels from a Windows Graphics Capture session on the top window (started on first use, kept
    running; the callback keeps the latest frame, and WGC only sends frames when the window changes)."""
    s = _wgc.get(top)
    if s is None or s["ctl"].is_finished():
        try:
            from windows_capture import WindowsCapture
        except ImportError:
            return None
        s = {"frame": None}
        try:
            cap = WindowsCapture(cursor_capture=False, draw_border=False, window_hwnd=top)

            @cap.event
            def on_frame_arrived(frame, control):
                s["frame"] = frame.frame_buffer.copy()  # the buffer is only valid inside the callback

            @cap.event
            def on_closed():
                s["frame"] = None

            s["ctl"] = cap.start_free_threaded()
            atexit.register(s["ctl"].stop)  # its native thread would otherwise keep Python from exiting
        except Exception as e:
            print(f"Windows Graphics Capture unavailable: {e}")
            return None
        _wgc[top] = s
        deadline = time.time() + 1
        while s["frame"] is None and time.time() < deadline:
            time.sleep(0.01)
    frame = s["frame"]
    if frame is None:
        return None
    # WGC frames cover the window's DWM bounds; crop out the child that draws Android.
    b, p = W.RECT(), W.POINT(0, 0)
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(W.HWND(top), 9, ctypes.byref(b), ctypes.sizeof(b)):  # 9 = EXTENDED_FRAME_BOUNDS
        _u.GetWindowRect(W.HWND(top), ctypes.byref(b))
    _u.ClientToScreen(hwnd, ctypes.byref(p))
    x, y = p.x - b.left, p.y - b.top
    crop = frame[max(0, y):y + h, max(0, x):x + w]
    return crop if crop.shape[:2] == (h, w) else None


def capture_window(title: str, device_size: Tuple[int, int], child_class: str = "BlueStacksApp") -> Optional[Image.Image]:
    """
    Screenshot of the emulator window titled `title`, scaled to the device resolution.

    child_class is the child window that draws the Android screen: "BlueStacksApp" for
    BlueStacks, "RenderWindow" for LDPlayer, "subWin" for MEmu.

    device_size is (width, height) from `wm size`; the result is rotated to match the window.
    Returns an RGBA PIL Image, or None when the window is missing, minimized, renders black or is
    much smaller than the device screen.
    """
    if sys.platform != "win32":
        return None
    # The Android screen is drawn in a nested child, without the toolbar and sidebar.
    top, hwnd = _find_top(title, child_class)
    if not hwnd or _u.IsIconic(top):
        return None
    r = W.RECT()
    _u.GetClientRect(hwnd, ctypes.byref(r))
    w, h = r.right, r.bottom
    # A window much smaller than the device would give a blurry upscaled frame (bad for OCR): use ADB.
    if w <= 0 or h <= 0 or max(w, h) < max(device_size) * 0.6:
        return None
    buf = _gdi_grab(hwnd, top, w, h, from_screen=False)  # PrintWindow: works covered; denied for elevated MEmu
    if buf is None:
        buf = _wgc_grab(top, hwnd, w, h)  # Windows Graphics Capture: works covered and across admin rights
    if buf is None:
        buf = _gdi_grab(hwnd, top, w, h, from_screen=True)  # last resort: visible pixels only
    if buf is None:
        return None
    if not buf[:, :, :3].any():  # all black: window not rendered yet
        return None
    long_side, short_side = max(device_size), min(device_size)
    size = (long_side, short_side) if w >= h else (short_side, long_side)
    if (w, h) != size:
        # a window bigger than the device is an upscale of the device frame: sample it (nearest)
        # instead of averaging, which blends neighbouring small dots into colours that aren't there
        bigger = w >= size[0] and h >= size[1]
        buf = cv2.resize(buf, size, interpolation=cv2.INTER_NEAREST if bigger else cv2.INTER_AREA)
    buf = cv2.cvtColor(buf, cv2.COLOR_BGRA2RGBA)
    buf[:, :, 3] = 255
    return Image.fromarray(buf, "RGBA")
