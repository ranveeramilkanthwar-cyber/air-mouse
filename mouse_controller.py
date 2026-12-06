"""Windows DPI-aware mouse controller built on user32 SendInput."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import time


# Windows API constants
INPUT_MOUSE = 0

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

WHEEL_DELTA = 120
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)


def _enable_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness so coordinates match physical screen pixels."""
    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


class MouseController:
    """Low-latency Windows mouse controller supporting move, clicks, drag, and scroll."""

    def __init__(self, use_virtual_desktop: bool = True) -> None:
        _enable_dpi_awareness()
        self._user32 = ctypes.windll.user32
        self._user32.SendInput.argtypes = (
            wintypes.UINT,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        )
        self._user32.SendInput.restype = wintypes.UINT
        self.use_virtual_desktop = use_virtual_desktop
        self.left_down = False
        self.right_down = False
        self.middle_down = False

    def screen_bounds(self) -> tuple[int, int, int, int]:
        """Return (left, top, width, height) of the target desktop area."""
        if self.use_virtual_desktop:
            left = self._user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
            top = self._user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
            width = self._user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
            height = self._user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
            if width > 0 and height > 0:
                return left, top, width, height
        width = self._user32.GetSystemMetrics(SM_CXSCREEN)
        height = self._user32.GetSystemMetrics(SM_CYSCREEN)
        return 0, 0, max(1, width), max(1, height)

    def cursor_pos(self) -> tuple[int, int]:
        """Return the current cursor (x, y) position in screen pixels."""
        pt = wintypes.POINT()
        self._user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def _send_mouse(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
        inp = _INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=dx,
                    dy=dy,
                    mouseData=wintypes.DWORD(data & 0xFFFFFFFF),
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def move_to(self, x: float, y: float) -> tuple[int, int]:
        """Move the OS cursor to absolute desktop coordinates (x, y)."""
        left, top, width, height = self.screen_bounds()
        cx = int(round(min(max(x, left), left + width - 1)))
        cy = int(round(min(max(y, top), top + height - 1)))

        nx = int(round((cx - left) * 65535 / max(1, width - 1)))
        ny = int(round((cy - top) * 65535 / max(1, height - 1)))

        flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
        if self.use_virtual_desktop:
            flags |= MOUSEEVENTF_VIRTUALDESK
        self._send_mouse(flags, dx=nx, dy=ny)
        return cx, cy

    def set_left_button(self, pressed: bool) -> None:
        """Press or release the left mouse button if state changed."""
        if pressed and not self.left_down:
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self.left_down = True
        elif not pressed and self.left_down:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self.left_down = False

    def left_click(self) -> None:
        """Emit a single left click."""
        self.set_left_button(True)
        self.set_left_button(False)

    def double_click(self) -> None:
        """Emit a double left click."""
        self.left_click()
        time.sleep(0.03)
        self.left_click()

    def right_click(self) -> None:
        """Emit a single right click."""
        self._send_mouse(MOUSEEVENTF_RIGHTDOWN)
        self._send_mouse(MOUSEEVENTF_RIGHTUP)

    def middle_click(self) -> None:
        """Emit a single middle click."""
        self._send_mouse(MOUSEEVENTF_MIDDLEDOWN)
        self._send_mouse(MOUSEEVENTF_MIDDLEUP)

    def scroll(self, dy: int = 0, dx: int = 0) -> None:
        """Scroll vertically (positive=up) and/or horizontally (positive=right)."""
        if dy != 0:
            self._send_mouse(MOUSEEVENTF_WHEEL, data=int(dy))
        if dx != 0:
            self._send_mouse(MOUSEEVENTF_HWHEEL, data=int(dx))

    def release_all(self) -> None:
        """Ensure all held mouse buttons are safely released."""
        if self.left_down:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self.left_down = False
        if self.right_down:
            self._send_mouse(MOUSEEVENTF_RIGHTUP)
            self.right_down = False
        if self.middle_down:
            self._send_mouse(MOUSEEVENTF_MIDDLEUP)
            self.middle_down = False
