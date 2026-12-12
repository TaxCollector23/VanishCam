"""Responsive keyboard controls on macOS.

OpenCV's macOS window handles one system event per waitKey() call. Moving the
mouse over the window queues many events, so a key press could take seconds to
arrive. Nothing in the camera window uses the mouse, so those events are dropped.
Keys typed in the Terminal window that started the app work too.

Every function does nothing on other systems.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import platform
import sys

IS_MAC = platform.system() == "Darwin"

# NSEvent types that can flood the queue: mouse moved, entered, exited, cursor
# update, rotate, gesture begin/end, scroll, gesture, magnify, swipe, pressure.
_POINTER_EVENT_MASK = sum(1 << kind for kind in (5, 8, 9, 17, 18, 19, 20, 22, 29, 30, 31, 34))
_discard = None


def _load_discard():
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    pointer = ctypes.c_void_p
    objc.objc_getClass.restype = pointer
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = pointer
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    get_app = ctypes.CFUNCTYPE(pointer, pointer, pointer)(("objc_msgSend", objc))
    send = ctypes.CFUNCTYPE(None, pointer, pointer, ctypes.c_ulonglong, pointer)(
        ("objc_msgSend", objc))
    app = get_app(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    selector = objc.sel_registerName(b"discardEventsMatchingMask:beforeEvent:")
    return lambda: send(app, selector, _POINTER_EVENT_MASK, None)


def discard_pointer_events() -> None:
    """Drop queued mouse and trackpad events so the next waitKey() sees the keyboard."""
    global _discard
    if not IS_MAC:
        return
    if _discard is None:
        try:
            _discard = _load_discard()
        except (OSError, AttributeError, TypeError):
            _discard = lambda: None
    _discard()


class TerminalKeys:
    """Read single key presses from the Terminal window, without needing Return."""

    def __init__(self):
        self._saved = None
        if not IS_MAC or sys.stdin is None or not sys.stdin.isatty():
            return
        import termios
        import tty

        self._fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)

    def read(self) -> int:
        """Return the next key code, or 255 when no key is waiting (like waitKey & 0xFF)."""
        if self._saved is None:
            return 255
        import os
        import select

        if not select.select([self._fd], [], [], 0)[0]:
            return 255
        data = os.read(self._fd, 32)
        # Arrow and function keys start with Escape; only a lone Escape means quit.
        return data[0] if len(data) == 1 else 255

    def close(self) -> None:
        if self._saved is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._saved = None


def normalize_key(key: int) -> int:
    """Treat capital letters (Caps Lock) like lower case."""
    return key + 32 if ord("A") <= key <= ord("Z") else key
