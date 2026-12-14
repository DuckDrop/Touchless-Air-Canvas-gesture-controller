"""
overlay.py - the full-screen, transparent, click-through window that the drawing is shown on.

Speed notes: the frame handed to update() may be SMALLER than the screen (the session
draws at 1280x720); it is stretched onto the screen here.
"""

import ctypes
import time

import cv2
import numpy as np

from winapi import IS_WINDOWS

if IS_WINDOWS:
    from ctypes import wintypes
    from winapi import (_user32, _gdi32, _kernel32, WNDPROC, WNDCLASSW, BITMAPINFO,
                        BITMAPINFOHEADER, BLENDFUNCTION, WS_POPUP, WS_EX_TOPMOST,
                        WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
                        SW_HIDE, SW_SHOWNOACTIVATE, SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE,
                        ULW_ALPHA, PM_REMOVE)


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


