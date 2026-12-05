"""
actions.py  -  Person 3: Integration and System Actions

Contains everything that "does something" in response to a gesture:

    SlideDeck        loads a folder of slide images and moves forward / back
    KeyController    presses the Left / Right arrow keys in the OS (pynput)
    PDFExporter      saves annotated slides and bundles them into one PDF (img2pdf)
    ShapeSnapper     turns a rough hand-drawn stroke into a clean shape (cv2.approxPolyDP)
    ActionManager    watches the gesture stream and fires the right action once

Nothing in this file needs a webcam, so every class can be tested on its own:
    python actions.py
"""

import os
import re
import time
import glob
import math
from datetime import datetime

import cv2
import numpy as np

# Optional libraries: the app still runs if they are missing, it just warns.
try:
    from pynput.keyboard import Controller as _PynputKeyboard, Key as _PynputKey
except Exception:  # ImportError, or no display on Linux
    _PynputKeyboard = None
    _PynputKey = None

try:
    import img2pdf
except ImportError:
    img2pdf = None


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def _natural_key(path):
    """Sort 'slide_2.png' before 'slide_10.png'."""
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def fit_to_frame(image, width, height, fill=(20, 20, 20)):
    """Resize an image to fit inside width x height without stretching it
    (adds dark bars at the sides or top/bottom, like a projector would)."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out = np.full((height, width, 3), fill, dtype=np.uint8)
    x0, y0 = (width - new_w) // 2, (height - new_h) // 2
    out[y0:y0 + new_h, x0:x0 + new_w] = resized
    return out


# --------------------------------------------------------------------------- #
#  Slides
# --------------------------------------------------------------------------- #
class SlideDeck:
    """A folder of slide images (slides/slide_1.png, slide_2.png, ...)."""

    def __init__(self, folder="slides", size=(1280, 720)):
        self.folder = folder
        self.width, self.height = size
        self.index = 0
        self.paths = []
        self._cache = {}
        self.reload()

    def reload(self):
        files = []
        if os.path.isdir(self.folder):
            for ext in IMAGE_EXTENSIONS:
                files += glob.glob(os.path.join(self.folder, "*" + ext))
                files += glob.glob(os.path.join(self.folder, "*" + ext.upper()))
        self.paths = sorted(set(files), key=_natural_key)
        self._cache.clear()
        self.index = min(self.index, max(len(self.paths) - 1, 0))
        return len(self.paths)

    def __len__(self):
        return len(self.paths)

    @property
    def has_slides(self):
        return len(self.paths) > 0

    def current(self):
        """The current slide, already resized to the window size (or None)."""
        if not self.has_slides:
            return None
        if self.index not in self._cache:
            img = cv2.imread(self.paths[self.index])
            if img is None:
                img = np.zeros((self.height, self.width, 3), np.uint8)
                cv2.putText(img, "Could not read " + os.path.basename(self.paths[self.index]),
                            (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            self._cache[self.index] = fit_to_frame(img, self.width, self.height)
        return self._cache[self.index].copy()

    def next(self):
        """Go forward. Returns True if the slide actually changed."""
        if self.index < len(self.paths) - 1:
            self.index += 1
            return True
        return False

    def prev(self):
        if self.index > 0:
            self.index -= 1
            return True
        return False

    def label(self):
        if not self.has_slides:
            return "No slides"
        return f"Slide {self.index + 1}/{len(self.paths)}"


# --------------------------------------------------------------------------- #
#  Keyboard forwarding (control PowerPoint / Google Slides / a PDF viewer)
# --------------------------------------------------------------------------- #
class KeyController:
    """Sends Left / Right arrow presses to whatever window has focus.

    Off by default, because while our own window has focus the key press
    would just come back to us. Turn it on (press K in the app) when you
    want to drive PowerPoint running in another window.
    """

    def __init__(self, enabled=False):
        self.available = _PynputKeyboard is not None
        self.enabled = enabled and self.available
        self._kb = _PynputKeyboard() if self.available else None

    def toggle(self):
        if not self.available:
            print("[actions] pynput is not installed: pip install pynput")
            return False
        self.enabled = not self.enabled
        return self.enabled

    def press(self, key_name):
        """key_name is 'right' or 'left'."""
        if not self.enabled or self._kb is None:
            return False
        key = _PynputKey.right if key_name == "right" else _PynputKey.left
        self._kb.press(key)
        self._kb.release(key)
        return True


# --------------------------------------------------------------------------- #
#  PDF notes exporter
# --------------------------------------------------------------------------- #
class PDFExporter:
    """Saves annotated frames and bundles them into one timestamped PDF.

    Each Save stores one PNG per slide (saving the same slide twice keeps
    the newest version), then rebuilds exports/notes_<time>.pdf so the PDF
    is always up to date.
    """

    def __init__(self, export_dir="exports"):
        self.stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_dir = os.path.join(export_dir, "session_" + self.stamp)
        self.pdf_path = os.path.join(export_dir, f"notes_{self.stamp}.pdf")
        self.saved = {}  # slide number -> png path
        self._snapshot_count = 0

    def save_slide(self, image, slide_number=None):
        """Save one annotated image. slide_number=None means 'free canvas'
        (no slides loaded): every save then becomes its own page."""
        os.makedirs(self.session_dir, exist_ok=True)
        if slide_number is None:
            self._snapshot_count += 1
            key = 1000 + self._snapshot_count
            name = f"snapshot_{self._snapshot_count:02d}.png"
        else:
            key = slide_number
            name = f"slide_{slide_number:02d}.png"
        path = os.path.join(self.session_dir, name)
        cv2.imwrite(path, image)
        self.saved[key] = path
        pdf = self.build_pdf()
        return path, pdf

    def build_pdf(self):
        if not self.saved:
            return None
        pages = [self.saved[k] for k in sorted(self.saved)]
        if img2pdf is None:
            print("[actions] img2pdf is not installed (pip install img2pdf); "
                  "PNG files were saved in", self.session_dir)
            return None
        # img2pdf refuses PNGs with an alpha channel; ours are plain BGR, so fine.
        with open(self.pdf_path, "wb") as f:
            f.write(img2pdf.convert(pages))
        return self.pdf_path


# --------------------------------------------------------------------------- #
#  Auto-shape snapping (Tier 3)
# --------------------------------------------------------------------------- #
class ShapeSnapper:
    """Recognises a rough stroke as a line/arrow, triangle, rectangle or circle."""

    MIN_POINTS = 12
    MIN_SIZE = 40  # pixels; ignore tiny scribbles

    def classify(self, points):
        """points: list of (x, y). Returns a dict describing the clean shape,
        or None if the stroke doesn't look like a shape."""
        if len(points) < self.MIN_POINTS:
            return None
        pts = np.array(points, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        size = max(w, h)
        if size < self.MIN_SIZE:
            return None

        start, end = pts[0].astype(float), pts[-1].astype(float)
        gap = np.linalg.norm(start - end)
        closed = gap < 0.3 * size

        if not closed:
            # Straight line? Measure how far points stray from the start-end line.
            length = np.linalg.norm(end - start)
            if length < self.MIN_SIZE:
                return None
            d = end - start
            dev = np.abs(d[0] * (pts[:, 1] - start[1]) - d[1] * (pts[:, 0] - start[0])) / length
            if dev.max() < 0.12 * length:
                return {"type": "arrow", "start": tuple(map(int, start)), "end": tuple(map(int, end))}
            return None

        contour = pts.reshape(-1, 1, 2)
        perimeter = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)
        if perimeter == 0 or area < 0.05 * size * size:
            return None
        circularity = 4 * math.pi * area / (perimeter * perimeter)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        corners = len(approx)

        if corners == 3:
            return {"type": "triangle", "points": approx.reshape(-1, 2)}
        if corners == 4 and circularity < 0.85:
            return {"type": "rectangle", "box": (x, y, w, h)}
        if circularity > 0.7:
            (cx, cy), r = cv2.minEnclosingCircle(contour)
            mean_r = float(np.mean(np.linalg.norm(pts - [cx, cy], axis=1)))
            return {"type": "circle", "center": (int(cx), int(cy)), "radius": int((r + mean_r) / 2)}
        if corners == 4:
            return {"type": "rectangle", "box": (x, y, w, h)}
        return None

    @staticmethod
    def draw(layer, shape, color, thickness):
        t = shape["type"]
        if t == "circle":
            cv2.circle(layer, shape["center"], shape["radius"], color, thickness, cv2.LINE_AA)
        elif t == "rectangle":
            x, y, w, h = shape["box"]
            cv2.rectangle(layer, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
        elif t == "triangle":
            cv2.polylines(layer, [shape["points"].reshape(-1, 1, 2)], True, color, thickness, cv2.LINE_AA)
        elif t == "arrow":
            cv2.arrowedLine(layer, shape["start"], shape["end"], color, thickness,
                            cv2.LINE_AA, tipLength=0.15)

    @staticmethod
    def erase_stroke(layer, points, thickness):
        """Remove the rough stroke (black = transparent on the canvas layer)."""
        pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(layer, [pts], False, (0, 0, 0), thickness + 8, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
#  Turning the gesture stream into one-off actions
# --------------------------------------------------------------------------- #
class ActionManager:
    """Reads Person 1's state dict every frame and decides when to fire an action.

    - SWIPE_LEFT / SWIPE_RIGHT fire once, with a cooldown, so one swipe = one slide.
    - FIST must be held for `fist_hold` seconds, then fires once per hold.
    - While drawing, holding still for `snap_hold` seconds asks for a shape snap.

    update() returns a list of event strings:
        "NEXT_SLIDE", "PREV_SLIDE", "SAVE", "SNAP"
    """

    def __init__(self, swipe_cooldown=0.6, fist_hold=1.0, snap_hold=0.8, still_px=10):
        self.swipe_cooldown = swipe_cooldown
        self.fist_hold = fist_hold
        self.snap_hold = snap_hold
        self.still_px = still_px

        self._last_swipe = 0.0
        self._prev_gesture = None
        self._fist_start = None
        self._fist_fired = False

        self.stroke = []           # points of the stroke currently being drawn
        self._still_since = None
        self._still_anchor = None
        self._snap_fired = False

    @property
    def fist_progress(self):
        """0..1 for drawing a 'hold to save' progress ring."""
        if self._fist_start is None or self._fist_fired:
            return 0.0
        return min((time.time() - self._fist_start) / self.fist_hold, 1.0)

    def update(self, state, now=None):
        now = time.time() if now is None else now
        events = []
        gesture = state.get("gesture") if state.get("hand_detected") else None
        cursor = state.get("cursor")

        # --- swipes (fire on the first frame of the swipe only) ---
        if gesture in ("SWIPE_LEFT", "SWIPE_RIGHT") and gesture != self._prev_gesture:
            if now - self._last_swipe >= self.swipe_cooldown:
                self._last_swipe = now
                events.append("NEXT_SLIDE" if gesture == "SWIPE_RIGHT" else "PREV_SLIDE")

        # --- fist held for 1 second ---
        if gesture == "FIST":
            if self._fist_start is None:
                self._fist_start, self._fist_fired = now, False
            elif not self._fist_fired and now - self._fist_start >= self.fist_hold:
                self._fist_fired = True
                events.append("SAVE")
        else:
            self._fist_start = None

        # --- stroke tracking + hold-still for shape snapping ---
        if gesture == "DRAW" and cursor is not None:
            cursor = (int(cursor[0]), int(cursor[1]))
            self.stroke.append(cursor)
            if self._still_anchor is None or _dist(cursor, self._still_anchor) > self.still_px:
                self._still_anchor, self._still_since = cursor, now
                self._snap_fired = False
            elif (not self._snap_fired and now - self._still_since >= self.snap_hold
                  and len(self.stroke) >= ShapeSnapper.MIN_POINTS):
                self._snap_fired = True
                events.append("SNAP")
        else:
            self.stroke = []
            self._still_anchor = self._still_since = None
            self._snap_fired = False

        self._prev_gesture = gesture
        return events

    def take_stroke(self):
        """Hand the current stroke to the snapper and start a fresh one."""
        pts, self.stroke = self.stroke, []
        return pts


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# --------------------------------------------------------------------------- #
#  Quick self-test:  python actions.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    snapper = ShapeSnapper()
    t = np.linspace(0, 2 * np.pi, 60)
    circle = [(int(300 + 100 * np.cos(a) + np.random.randint(-4, 5)),
               int(300 + 100 * np.sin(a) + np.random.randint(-4, 5))) for a in t]
    rect = ([(100 + i * 5, 100) for i in range(40)] + [(300, 100 + i * 4) for i in range(40)] +
            [(300 - i * 5, 260) for i in range(40)] + [(100, 260 - i * 4) for i in range(40)])
    line = [(50 + i * 6, 400 + (i % 3)) for i in range(50)]
    for name, s in [("circle", circle), ("rectangle", rect), ("line", line)]:
        print(f"{name:9s} ->", (snapper.classify(s) or {}).get("type"))

    am = ActionManager()
    ev = []
    for i in range(30):
        ev += am.update({"hand_detected": True, "gesture": "FIST", "cursor": (0, 0)}, now=i * 0.05)
    ev += am.update({"hand_detected": True, "gesture": "SWIPE_RIGHT", "cursor": (0, 0)}, now=2.0)
    ev += am.update({"hand_detected": True, "gesture": "SWIPE_RIGHT", "cursor": (0, 0)}, now=2.05)
    print("events  ->", ev)

    deck = SlideDeck("slides")
    print("slides  ->", deck.label())
