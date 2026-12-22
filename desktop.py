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

import os
import threading
import time

import cv2
import numpy as np

# the pieces live in their own files; they are re-exported here so  desktop.X  still works
from winapi import (IS_WINDOWS, PPT_PROCESSES, enable_dpi_awareness, screen_size,
                    foreground_info, find_powerpoint, activate_window, grab_screen)
from overlay import Overlay
from desktop_input import (Hotkeys, MouseClicker, DwellClicker,
                           DWELL_HOLD, DWELL_RADIUS, DWELL_REARM)

CLICK_MIN_Y_PAD = 20    # no dwell clicks inside the toolbar strip (+ this padding)
DRAW_QUIET = 0.6        # no clicks for this long after drawing / erasing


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
        # DRAW mode ignores swipes (no accidental slide changes); SLIDES mode ignores shape snap
        events = self.canvas.filter_events(events)
        if self.canvas.save_requested:
            self.canvas.save_requested = False
            events.append("SAVE")
        if self.canvas.clear_requested:
            self.canvas.clear_requested = False
            self.canvas.clear()

        step = self.canvas.slide_request                # toolbar PREV / NEXT buttons (slides mode)
        if step:
            self.canvas.slide_request = 0
            self._swipe(step, in_ppt, own_window)
        if self.canvas.notice:
            self.say(self.canvas.notice)
            self.canvas.notice = None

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
                   and cursor[1] > (self.canvas.ui_bottom + CLICK_MIN_Y_PAD) / self.k   # toolbar and open menu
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
