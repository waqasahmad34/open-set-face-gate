"""Camera window helpers: show a frame, and stop on q or the close button."""

from __future__ import annotations

import contextlib
import sys

import cv2
import numpy as np

_ready: set[str] = set()


def _enable_macos_close_button(title: str) -> None:
    """OpenCV creates macOS windows with the red close button disabled; enable it."""
    import ctypes
    import ctypes.util

    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    ptr = ctypes.c_void_p
    objc.objc_getClass.restype = objc.sel_registerName.restype = ptr
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def send(obj, selector: bytes, *args, returns=ptr, types=()):
        call = ctypes.CFUNCTYPE(returns, ptr, ptr, *types)(("objc_msgSend", objc))
        return call(obj, objc.sel_registerName(selector), *args)

    app = send(objc.objc_getClass(b"NSApplication"), b"sharedApplication")
    windows = send(app, b"windows")
    for i in range(send(windows, b"count", returns=ctypes.c_ulong)):
        win = send(windows, b"objectAtIndex:", i, types=(ctypes.c_ulong,))
        name = send(send(win, b"title"), b"UTF8String", returns=ctypes.c_char_p)
        if name != title.encode():
            continue
        # OpenCV still owns the window, so closing must hide it, not free it.
        send(win, b"setReleasedWhenClosed:", False, returns=None, types=(ctypes.c_bool,))
        mask = send(win, b"styleMask", returns=ctypes.c_ulong)
        closable = 1 << 1  # NSWindowStyleMaskClosable
        send(win, b"setStyleMask:", mask | closable, returns=None, types=(ctypes.c_ulong,))


def show(title: str, frame: np.ndarray) -> bool:
    """Show a frame; return False once the user pressed q or closed the window."""
    try:
        # Check before imshow, which could open a closed window again.
        if title in _ready and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            return False
        cv2.imshow(title, frame)
        key = cv2.waitKey(1) & 0xFF
        if title not in _ready:
            if sys.platform == "darwin":
                with contextlib.suppress(Exception):  # q still works without the button
                    _enable_macos_close_button(title)
            _ready.add(title)
            return key != ord("q")
        return key != ord("q") and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        print("[display] no GUI window available: run `uv pip install opencv-python`,")
        print("          or set FACEGATE_DISPLAY=false in .env to run without a window")
        raise SystemExit(1) from None


def close_all() -> None:
    _ready.clear()
    with contextlib.suppress(cv2.error):
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # let the window system process the close
