"""
desktop_input.py - the "hands" of desktop mode: the global hotkey (Ctrl+Alt+D),
real mouse clicks, and the dwell-click logic (hold still ~0.8 s = click).
"""

import math
import time

DWELL_HOLD = 0.8        # seconds of holding still to click
DWELL_RADIUS = 40       # pixels the cursor may wander while dwelling
DWELL_REARM = 90        # pixels to move away after a click before the next one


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
