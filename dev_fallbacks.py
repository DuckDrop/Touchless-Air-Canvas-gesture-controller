"""
dev_fallbacks.py  -  stand-ins used by main.py until vision.py / canvas.py are ready.

MouseTracker   pretends to be Person 1's HandTracker, driven by the mouse:
                   move mouse         -> HOVER
                   hold left button   -> DRAW
                   hold right button  -> ERASE
                   A / D keys         -> SWIPE_LEFT / SWIPE_RIGHT
                   F key              -> FIST (held for 1.2 s)
SimpleCanvas   a bare-bones version of Person 2's DrawingCanvas so the
               app is usable end to end. Number keys 1-5 change colour.

Both return / accept exactly the shared `state` dict from the project plan,
so swapping in the real modules needs no change in main.py.
"""

import math
import time

import cv2
import numpy as np


class MouseTracker:
    def __init__(self, window_name):
        self.cursor = (640, 360)
        self.left = False
        self.right = False
        self._forced = None        # (gesture, until_time) for keyboard-faked gestures
        cv2.setMouseCallback(window_name, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        self.cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.left = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.left = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.right = True
        elif event == cv2.EVENT_RBUTTONUP:
            self.right = False

    def handle_key(self, key):
        """Called by main.py with the key from cv2.waitKey. Returns True if used."""
        now = time.time()
        if key in (ord("a"), ord("A")):
            self._forced = ("SWIPE_LEFT", now + 0.1)
        elif key in (ord("d"), ord("D")):
            self._forced = ("SWIPE_RIGHT", now + 0.1)
        elif key in (ord("f"), ord("F")):
            self._forced = ("FIST", now + 1.2)
        else:
            return False
        return True

    def process(self, frame):
        if self._forced and time.time() < self._forced[1]:
            gesture = self._forced[0]
        elif self.left:
            gesture = "DRAW"
        elif self.right:
            gesture = "ERASE"
        else:
            gesture = "HOVER"
        return {
            "hand_detected": True,
            "cursor": self.cursor,
            "gesture": gesture,
            "pinch_distance": 100.0,
        }


class SimpleCanvas:
    COLORS = [(0, 0, 255), (255, 0, 0), (0, 200, 0), (0, 255, 255), (255, 255, 255)]

    def __init__(self, width=1280, height=720):
        self.layer = np.zeros((height, width, 3), np.uint8)   # black = transparent
        self.color = self.COLORS[0]
        self.thickness = 6
        self._last = None
        self.save_requested = False
        self.clear_requested = False

    def clear(self):
        self.layer[:] = 0
        self._last = None

    def handle_key(self, key):
        if ord("1") <= key <= ord("5"):
            self.color = self.COLORS[key - ord("1")]
            return True
        return False

    def update(self, state, frame):
        g = state.get("gesture") if state.get("hand_detected") else None
        cur = state.get("cursor")
        if g == "DRAW" and cur:
            if self._last is not None and math.dist(self._last, cur) < 150:
                cv2.line(self.layer, self._last, cur, self.color, self.thickness, cv2.LINE_AA)
            self._last = cur
        else:
            self._last = None
        if g == "ERASE" and cur:
            cv2.circle(self.layer, cur, 50, (0, 0, 0), -1)

        mask = self.layer.any(axis=2)
        out = frame.copy()
        out[mask] = self.layer[mask]

        if cur and g:
            if g == "ERASE":
                cv2.circle(out, cur, 50, (200, 200, 200), 2)
            else:
                cv2.circle(out, cur, 8, self.color, -1)
                cv2.circle(out, cur, 10, (255, 255, 255), 1)
        cv2.putText(out, f"[fallback canvas] {g or 'NO HAND'}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return out
