"""
desktop.py  -  Desktop mode for the Air-Canvas controller (Windows).

Press  O  in the app window, or  Ctrl+Alt+D  from anywhere, to switch it on/off.

While ON:
  * a transparent, click-through overlay covers the whole screen. Your strokes,
    the toolbar and the hand cursor are drawn on it, on top of ANY window
    (a PowerPoint slideshow included). The overlay never takes keyboard focus.
  * the same gestures as the normal window work on the desktop:
        index finger            draw            palm            erase / clear
        two fingers             hover           fist (1 s)      save annotated screen to PDF
        hold still after drawing -> shape snap  toolbar buttons -> dwell, like in the window
  * a CLICK is a dwell click: hold two fingers still over a spot for ~0.8 s
    (a green ring fills) and it clicks there.
  * when PowerPoint is the window in front, swipes send Left / Right arrow keys to
    it, notes are kept per slide, and dwell clicks are switched off (so a click can
    never advance your slide by accident).

Nothing is recorded continuously. The screen is captured only when you save a
slide (fist / SAVE button), and only the focused window's program name is read
to decide whether PowerPoint is in front.
"""

import ctypes
import math
import os
import threading
import time

import cv2
import numpy as np

IS_WINDOWS = os.name == "nt"

PPT_PROCESSES = {"powerpnt.exe", "wpp.exe"}   # PowerPoint, WPS Presentation

DWELL_HOLD = 0.8        # seconds of holding still to click
DWELL_RADIUS = 40       # pixels the cursor may wander while dwelling
DWELL_REARM = 90        # pixels to move away after a click before the next one
CLICK_MIN_Y_PAD = 20    # no dwell clicks inside the toolbar strip (+ this padding)
DRAW_QUIET = 0.6        # no clicks for this long after drawing / erasing


# --------------------------------------------------------------------------- #
#  Win32 plumbing (only touched on Windows)
# --------------------------------------------------------------------------- #
if IS_WINDOWS:
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT,
                                 wintypes.WPARAM, wintypes.LPARAM)

    class WNDCLASSW(ctypes.Structure):
        _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                    ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                    ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                    ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                    ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                    ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                    ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                    ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD)]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 1)]

    class BLENDFUNCTION(ctypes.Structure):
        _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                    ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]

    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.DefWindowProcW.restype = LRESULT
    _user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
    _user32.RegisterClassW.restype = wintypes.ATOM
    _user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                        wintypes.DWORD, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, wintypes.HWND,
                                        wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    _user32.CreateWindowExW.restype = wintypes.HWND
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, wintypes.UINT]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                     wintypes.UINT, wintypes.UINT, wintypes.UINT]
    _user32.PeekMessageW.restype = wintypes.BOOL
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.restype = LRESULT
    _user32.GetDC.argtypes = [wintypes.HWND]
    _user32.GetDC.restype = wintypes.HDC
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.UpdateLayeredWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                            ctypes.POINTER(wintypes.SIZE), wintypes.HDC,
                                            ctypes.POINTER(wintypes.POINT), wintypes.COLORREF,
                                            ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]
    _user32.UpdateLayeredWindow.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int

    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
                                        ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
    _gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]

    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                                     wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    ENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = [ENUMPROC, wintypes.LPARAM]
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetWindow.restype = wintypes.HWND
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]

    WS_POPUP = 0x80000000
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = 0x8, 0x20, 0x80
    WS_EX_LAYERED, WS_EX_NOACTIVATE = 0x80000, 0x08000000
    SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
    SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x1, 0x2, 0x10
    ULW_ALPHA = 2
    PM_REMOVE = 1
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def enable_dpi_awareness():
    """Call once, before any window exists, so pixel coordinates are real pixels."""
    if not IS_WINDOWS:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def screen_size():
    if not IS_WINDOWS:
        return 1920, 1080
    return int(_user32.GetSystemMetrics(0)), int(_user32.GetSystemMetrics(1))


def foreground_info():
    """(program name in lower case, window title, process id) of the window in front."""
    if not IS_WINDOWS:
        return "", "", 0
    try:
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return "", "", 0
        pid = wintypes.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        title = ctypes.create_unicode_buffer(256)
        _user32.GetWindowTextW(hwnd, title, 256)
        name = ""
        handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if handle:
            try:
                buf = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(1024)
                if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                    name = os.path.basename(buf.value).lower()
            finally:
                _kernel32.CloseHandle(handle)
        return name, title.value, int(pid.value)
    except Exception:
        return "", "", 0


def _proc_name(pid):
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value).lower()
        return ""
    finally:
        _kernel32.CloseHandle(handle)


def find_powerpoint():
    """The PowerPoint window to send slides to: (hwnd, is_slideshow), or None if not open.
    A running slideshow window is preferred over the normal editing window."""
    if not IS_WINDOWS:
        return None
    found = []

    def visit(hwnd, _):
        try:
            if not _user32.IsWindowVisible(hwnd):
                return True
            pid = wintypes.DWORD(0)
            _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if _proc_name(pid.value) not in PPT_PROCESSES:
                return True
            cls = ctypes.create_unicode_buffer(64)
            _user32.GetClassNameW(hwnd, cls, 64)
            title = ctypes.create_unicode_buffer(256)
            _user32.GetWindowTextW(hwnd, title, 256)
            if cls.value == "screenClass":
                found.append((0, hwnd, True))
            elif title.value and not _user32.GetWindow(hwnd, 4):    # 4 = has no owner
                found.append((1, hwnd, False))
        except Exception:
            pass
        return True

    try:
        _user32.EnumWindows(ENUMPROC(visit), 0)
    except Exception:
        return None
    if not found:
        return None
    found.sort(key=lambda item: item[0])
    return found[0][1], found[0][2]


def activate_window(hwnd):
    """Bring a window to the front (Windows only lets this through after a key event)."""
    if not IS_WINDOWS:
        return False
    try:
        if _user32.IsIconic(hwnd):
            _user32.ShowWindow(hwnd, 9)                 # SW_RESTORE
        _user32.keybd_event(0x12, 0, 0, 0)              # tap ALT so SetForegroundWindow is allowed
        _user32.keybd_event(0x12, 0, 2, 0)
        _user32.SetForegroundWindow(hwnd)
        return _user32.GetForegroundWindow() == hwnd
    except Exception:
        return False


def grab_screen(size=None):
    """Screenshot of the primary screen as BGR. Layered windows (our overlay) are NOT included."""
    from PIL import ImageGrab
    img = np.array(ImageGrab.grab())
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if size is not None and (bgr.shape[1], bgr.shape[0]) != tuple(size):
        bgr = cv2.resize(bgr, tuple(size))
    return bgr


# --------------------------------------------------------------------------- #
#  The overlay window
# --------------------------------------------------------------------------- #
class Overlay:
    """Full-screen, transparent, always-on-top, click-through window.

    update(bgr): any pixel that is pure black is see-through, everything else is drawn.
    Must be used from the same thread every time (it needs a message pump).
    """

    CLASS_NAME = "AirCanvasOverlayWindow"

    def __init__(self, width, height):
        if not IS_WINDOWS:
            raise RuntimeError("the overlay only works on Windows")
        self.w, self.h = int(width), int(height)
        self.visible = False
        self._last_top = 0.0
        self._wndproc = WNDPROC(lambda hwnd, msg, wp, lp: _user32.DefWindowProcW(hwnd, msg, wp, lp))
        hinst = _kernel32.GetModuleHandleW(None)

        wc = WNDCLASSW()
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = hinst
        wc.lpszClassName = self.CLASS_NAME
        _user32.RegisterClassW(ctypes.byref(wc))        # fails harmlessly if already registered

        ex = (WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST |
              WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        self.hwnd = _user32.CreateWindowExW(ex, self.CLASS_NAME, "Air-Canvas overlay", WS_POPUP,
                                            0, 0, self.w, self.h, None, None, hinst, None)
        if not self.hwnd:
            raise RuntimeError(f"could not create the overlay window (error {ctypes.get_last_error()})")

        self._screen_dc = _user32.GetDC(None)
        self._mem_dc = _gdi32.CreateCompatibleDC(self._screen_dc)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = self.w
        bmi.bmiHeader.biHeight = -self.h                # negative = rows run top to bottom
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0
        bits = ctypes.c_void_p()
        self._bitmap = _gdi32.CreateDIBSection(self._mem_dc, ctypes.byref(bmi), 0,
                                               ctypes.byref(bits), None, 0)
        if not self._bitmap or not bits.value:
            raise RuntimeError("could not create the overlay bitmap")
        self._old = _gdi32.SelectObject(self._mem_dc, self._bitmap)
        raw = (ctypes.c_ubyte * (self.w * self.h * 4)).from_address(bits.value)
        self._pixels = np.frombuffer(raw, dtype=np.uint8).reshape(self.h, self.w, 4)
        self._size = wintypes.SIZE(self.w, self.h)
        self._origin = wintypes.POINT(0, 0)
        self._blend = BLENDFUNCTION(0, 0, 255, 1)       # AC_SRC_OVER, constant 255, per-pixel alpha

    def show(self):
        _user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
        self.visible = True
        self._raise()

    def hide(self):
        _user32.ShowWindow(self.hwnd, SW_HIDE)
        self.visible = False

    def _raise(self):
        _user32.SetWindowPos(self.hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        self._last_top = time.time()

    def pump(self):
        msg = wintypes.MSG()
        while _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            _user32.TranslateMessage(ctypes.byref(msg))
            _user32.DispatchMessageW(ctypes.byref(msg))

    def update(self, bgr):
        if not self.visible:
            return
        # pure black = see-through; the frame may be smaller than the screen (faster) and is stretched
        biggest = cv2.max(cv2.max(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])
        alpha = cv2.threshold(biggest, 0, 255, cv2.THRESH_BINARY)[1]
        small = np.empty((bgr.shape[0], bgr.shape[1], 4), np.uint8)
        cv2.mixChannels([bgr, alpha], [small], [0, 0, 1, 1, 2, 2, 3, 3])
        if small.shape[0] == self.h and small.shape[1] == self.w:
            self._pixels[:] = small
        else:
            cv2.resize(small, (self.w, self.h), dst=self._pixels, interpolation=cv2.INTER_LINEAR)
        _user32.UpdateLayeredWindow(self.hwnd, self._screen_dc, None, ctypes.byref(self._size),
                                    self._mem_dc, ctypes.byref(self._origin), 0,
                                    ctypes.byref(self._blend), ULW_ALPHA)
        self.pump()
        if time.time() - self._last_top > 2.0:          # stay above a slideshow that grabs the top
            self._raise()

    def close(self):
        try:
            self.hide()
            _user32.DestroyWindow(self.hwnd)
            _gdi32.SelectObject(self._mem_dc, self._old)
            _gdi32.DeleteObject(self._bitmap)
            _gdi32.DeleteDC(self._mem_dc)
            _user32.ReleaseDC(None, self._screen_dc)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
#  Global hotkey (Ctrl+Alt+D) and mouse clicks, both via pynput
# --------------------------------------------------------------------------- #
class Hotkeys:
    def __init__(self, on_toggle):
        self._listener = None
        try:
            from pynput import keyboard
            self._listener = keyboard.GlobalHotKeys({"<ctrl>+<alt>+d": on_toggle})
            self._listener.daemon = True
            self._listener.start()
        except Exception as error:
            print(f"[desktop] global hotkey not available ({error}); use the O key in the app window")

    def stop(self):
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass


class MouseClicker:
    def __init__(self):
        from pynput.mouse import Controller, Button
        self._mouse = Controller()
        self._button = Button.left

    def click(self, x, y):
        self._mouse.position = (int(x), int(y))
        time.sleep(0.02)
        self._mouse.click(self._button, 1)


class DwellClicker:
    """Hold the hover pose still -> click. Re-arms after you move away or change pose."""

    def __init__(self, click_fn):
        self.click_fn = click_fn
        self.anchor = None
        self.since = 0.0
        self.armed = True
        self.last_click = None
        self.progress = 0.0

    def reset(self):
        self.anchor, self.progress = None, 0.0

    def update(self, now, gesture, cursor, allowed):
        """Returns the click position if a click was just made, else None."""
        if not allowed or cursor is None or gesture != "HOVER":
            self.reset()
            if gesture != "HOVER":
                self.armed = True
            return None
        if (not self.armed and self.last_click is not None
                and math.dist(cursor, self.last_click) > DWELL_REARM):
            self.armed = True
        if self.anchor is None or math.dist(cursor, self.anchor) > DWELL_RADIUS:
            self.anchor, self.since, self.progress = cursor, now, 0.0
            return None
        if not self.armed:
            self.progress = 0.0
            return None
        self.progress = min((now - self.since) / DWELL_HOLD, 1.0)
        if self.progress >= 1.0:
            point = self.anchor
            self.click_fn(*point)
            self.last_click, self.armed = point, False
            self.anchor, self.progress = None, 0.0
            return point
        return None


# --------------------------------------------------------------------------- #
#  The session that ties it together
# --------------------------------------------------------------------------- #
class DesktopSession:
    def __init__(self, frame_size=(1280, 720), size=None, overlay=None, clicker=None,
                 keys=None, exporter=None, foreground=None, grabber=None,
                 finder=None, activator=None, render_width=1280):
        from canvas import DrawingCanvas, TOOLBAR_H
        from actions import ActionManager, ShapeSnapper, KeyController, PDFExporter

        self.frame_w, self.frame_h = frame_size
        self.w, self.h = size or screen_size()
        self.toolbar_h = TOOLBAR_H
        # draw on a smaller canvas (same layout as the window) and stretch it onto the screen: much faster
        self.rw = min(self.w, render_width)
        self.rh = max(1, int(round(self.h * self.rw / self.w)))
        self.k = self.rw / self.w                      # screen pixels -> canvas pixels
        self.canvas = DrawingCanvas(self.rw, self.rh)
        self._find_ppt = finder or find_powerpoint
        self._activate = activator or activate_window
        self.actions = ActionManager()
        self.snapper = ShapeSnapper()
        self.keys = keys if keys is not None else KeyController(enabled=True)
        self.exporter = exporter if exporter is not None else PDFExporter("exports")
        self.overlay = overlay if overlay is not None else Overlay(self.w, self.h)
        if clicker is None:
            try:
                clicker = MouseClicker().click
            except Exception as error:
                print(f"[desktop] mouse clicks unavailable ({error}); install pynput")
                clicker = lambda x, y: None
        self.dwell = DwellClicker(clicker)
        self._foreground = foreground or foreground_info
        self._grab = grabber or (lambda: grab_screen((self.w, self.h)))
        self._blank = np.zeros((self.rh, self.rw, 3), np.uint8)

        self.active = False
        self.slide = 0                      # counted from 0 as you swipe in PowerPoint
        self.layers = {}                    # slide number -> saved strokes
        self.focus = ""
        self.message = None
        self.click_flash = None             # (point, until)
        self.save_flash_until = 0.0
        self.last_draw = 0.0

    # ----- on / off --------------------------------------------------------- #
    def toggle(self):
        self.active = not self.active
        if self.active:
            self.overlay.show()
            self.dwell.reset()
            self.say("Desktop mode ON  -  Ctrl+Alt+D (or O) to turn off", 4)
        else:
            self.overlay.hide()
        return self.active

    def close(self):
        self.active = False
        try:
            self.overlay.close()
        except Exception:
            pass

    def say(self, text, seconds=2.5):
        self.message = (text, time.time() + seconds)
        print("[desktop]", text)

    # ----- one frame -------------------------------------------------------- #
    def _map_state(self, state):
        mapped = dict(state)                            # in SCREEN pixels
        cursor = state.get("cursor")
        if cursor is not None:
            mapped["cursor"] = (int(cursor[0] * self.w / self.frame_w),
                                int(cursor[1] * self.h / self.frame_h))
        return mapped

    def _to_canvas(self, screen):
        mapped = dict(screen)                           # in CANVAS pixels
        cursor = screen.get("cursor")
        if cursor is not None:
            mapped["cursor"] = (int(cursor[0] * self.k), int(cursor[1] * self.k))
        return mapped

    def process(self, state, now=None):
        """Run one frame: gestures -> actions on the desktop, then redraw the overlay."""
        now = time.time() if now is None else now
        name, title, pid = self._foreground()
        if name != self.focus:
            self.focus = name
            print(f"[desktop] focus: {name or '?'}  ({title[:50]})")
        in_ppt = name in PPT_PROCESSES
        own_window = pid == os.getpid()

        screen = self._map_state(state)
        cursor = screen.get("cursor") if screen.get("hand_detected") else None
        gesture = screen.get("gesture")
        if gesture in ("DRAW", "ERASE", "CLEAR"):
            self.last_draw = now

        canvas_state = self._to_canvas(screen)
        events = self.actions.update(canvas_state, now)
        if self.canvas.save_requested:
            self.canvas.save_requested = False
            events.append("SAVE")
        if self.canvas.clear_requested:
            self.canvas.clear_requested = False
            self.canvas.clear()

        for ev in events:
            if ev == "NEXT_SLIDE":
                self._swipe(+1, in_ppt, own_window)
            elif ev == "PREV_SLIDE":
                self._swipe(-1, in_ppt, own_window)

        if "SNAP" in events:
            stroke = self.actions.take_stroke()
            shape = self.snapper.classify(stroke)
            if shape:
                self.snapper.erase_stroke(self.canvas.layer, stroke, self.canvas.thickness)
                self.snapper.draw(self.canvas.layer, shape, self.canvas.color, self.canvas.thickness)
                self.say(f"Snapped to {shape['type']}")

        # dwell click (never inside PowerPoint, the toolbar strip, or right after drawing)
        allowed = (not in_ppt and cursor is not None
                   and cursor[1] > (self.toolbar_h + CLICK_MIN_Y_PAD) / self.k
                   and now - self.last_draw > DRAW_QUIET)
        clicked = self.dwell.update(now, gesture, cursor, allowed)
        if clicked:
            self.click_flash = (clicked, now + 0.3)
            print(f"[desktop] click at {clicked[0]}, {clicked[1]}")

        out = self.canvas.update(canvas_state, self._blank)
        self._draw_extras(out, now, cursor, in_ppt)

        if "SAVE" in events:
            self._save()
            self._draw_extras(out, now, cursor, in_ppt)
        self.overlay.update(out)
        return events

    def _swipe(self, step, in_ppt, own_window):
        if not in_ppt:
            target = self._find_ppt()
            if target is None:
                self.say("Swipe ignored - PowerPoint is not open")
                return
            hwnd, slideshow = target
            # take PowerPoint to the front for you if a slideshow is running, or if you are
            # in this app / on the bare desktop; never yank it from some other busy window
            if not (slideshow or own_window or self.focus in ("", "explorer.exe")):
                self.say("Swipe ignored - PowerPoint is not in front")
                return
            if not self._activate(hwnd):
                self.say("Could not bring PowerPoint to the front - click it once")
                return
            time.sleep(0.12)
        self.keys.press("right" if step > 0 else "left")
        layer = self.canvas.layer
        self.layers[self.slide] = layer.copy()
        self.slide = max(0, self.slide + step)
        layer[:] = self.layers.get(self.slide, 0)
        self.say(f"Slide {self.slide + 1}")

    def _save(self):
        try:
            screen = self._grab().copy()
            layer = cv2.resize(self.canvas.layer, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
            mask = layer.any(axis=2)
            screen[mask] = layer[mask]                  # screen + strokes, no toolbar or cursor
            image = screen
            png, pdf = self.exporter.save_slide(image, self.slide + 1)
            self.save_flash_until = time.time() + 0.4
            self.say(f"Saved -> {pdf or png}", 4)
        except Exception as error:
            self.say(f"Save failed: {error}", 4)

    # ----- drawing the extras on the overlay -------------------------------- #
    def _draw_extras(self, out, now, cursor, in_ppt):
        k = self.k
        H, W = out.shape[:2]
        r = max(int(30 * k * 1.5), 14)

        def at(p):
            return (int(p[0] * k), int(p[1] * k))

        if self.dwell.anchor is not None and self.dwell.progress > 0:
            cv2.ellipse(out, at(self.dwell.anchor), (r, r), -90, 0,
                        int(360 * self.dwell.progress), (0, 255, 0), 5, cv2.LINE_AA)
        if self.click_flash and now < self.click_flash[1]:
            grow = 1.0 - (self.click_flash[1] - now) / 0.3
            cv2.circle(out, at(self.click_flash[0]), int(r * (1 + grow)),
                       (0, 255, 255), 4, cv2.LINE_AA)
        p = self.actions.fist_progress
        if p > 0 and cursor is not None:
            cv2.ellipse(out, at(cursor), (int(r * 1.3),) * 2, -90, 0,
                        int(360 * p), (0, 255, 0), 5, cv2.LINE_AA)
        if self.message and now < self.message[1]:
            text = self.message[0]
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            x, y = 20, H - 40
            cv2.rectangle(out, (x - 10, y - th - 12), (x + tw + 10, y + 12), (40, 40, 40), -1)
            cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
        if time.time() < self.save_flash_until:
            cv2.rectangle(out, (0, 0), (W - 1, H - 1), (0, 255, 0), 8)
