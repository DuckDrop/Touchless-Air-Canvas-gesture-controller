"""
canvas.py  -  Ibrahim's module. Drawing surface, toolbar, dropdown menu, cursor and laser.



  Activation keys:   W = drawing mode    L = slides mode    M or Tab = switch
  Or hover the DRAW / SLIDES tab on the toolbar.

  Other keys:  1-9 pick colour    [ / ]  thinner / thicker    E  toggle eraser
  v = webcam fullscreen


"""

import time
from collections import deque

import cv2
import numpy as np

TOOLBAR_H = 70
DWELL_SECONDS = 0.7
MIN_THICK, MAX_THICK = 2, 30
SMOOTHING = 0.6          
LASER_FADE = 0.8         
MENU_CLOSE_DELAY = 0.8   

MODE_DRAW, MODE_SLIDES = "draw", "slides"
MODE_COLORS = {MODE_DRAW: (255, 200, 0), MODE_SLIDES: (0, 140, 255)}      
MODE_LABELS = {MODE_DRAW: "DRAW", MODE_SLIDES: "SLIDES"}
MODE_HINTS = {
    MODE_DRAW:   ("index: draw     palm: erase", "2 fingers: pick     fist 1s: save"),
    MODE_SLIDES: ("swipe: prev / next slide", "index: laser     fist 1s: save"),
}
MODE_NOTICES = {
    MODE_DRAW:   "DRAWING mode - index finger draws, palm erases",
    MODE_SLIDES: "SLIDES mode - swipe to change slide, index finger = laser",
}
LASER_COLOR = (60, 60, 255)

STROKE_WIDTHS = [2, 4, 6, 10, 16, 24]

# Black is reserved for "nothing drawn", so it is not in the palette.

PALETTE = [
    ("red",    (0, 0, 255)),
    ("green",  (0, 200, 0)),
    ("blue",   (255, 90, 0)),
    ("yellow", (0, 230, 255)),
    ("white",  (255, 255, 255)),
    ("purple", (200, 0, 200)),
    ("orange", (0, 140, 255)),
    ("cyan",   (255, 255, 0)),
    ("pink",   (180, 105, 255)),
    ("lime",   (0, 255, 128)),
    ("brown",  (30, 75, 140)),
    ("grey",   (160, 160, 160)),
]
NUMBER_KEYS = min(9, len(PALETTE))


class DrawingCanvas:
    def __init__(self, width=1280, height=720):
        self.w, self.h = width, height
        self.layer = np.zeros((height, width, 3), np.uint8)

        self.mode = MODE_DRAW
        self.color = PALETTE[0][1]
        self.thickness = 6
        self.eraser = False

        self.save_requested = False
        self.clear_requested = False
        self.slide_request = 0          
        self.notice = None             
        self.menu_open = False

        self._prev = None
        self._smooth = None
        self._hover = None
        self._hover_t = 0.0
        self._latched = None
        self._progress = 0.0
        self._menu_out_since = None
        self._trail = deque()           

        self._bars = self._build_bars()
        self._menu = self._build_menu()

    def update(self, state, frame):
        now = time.time()
        out = frame.copy()
        if out.shape[:2] != (self.h, self.w):
            out = cv2.resize(out, (self.w, self.h))

        cursor, drawing, erasing = self._read_state(state)
        pen_down = erase_now = laser_on = False
        pos = None

        if cursor is None:                                  
            self._end_stroke()
            self._reset_hover()
            self._latched = None                             
            self._smooth = None
        else:
            x, y = self._smooth_point(cursor)
            pos = (x, y)
            if self._in_ui(x, y):                            
                self._end_stroke()
                self._dwell(x, y, now)
            else:
                self._reset_hover()
                self._latched = None
                if self.mode == MODE_DRAW:
                    erase_now = erasing or (self.eraser and drawing)
                    pen_down = drawing or erasing
                    if pen_down:
                        self._stroke(x, y, erase_now)
                    else:
                        self._end_stroke()
                else:                                      
                    self._end_stroke()
                    laser_on = drawing
                    if laser_on:
                        self._trail.append((x, y, now))
        self._menu_tick(pos, now)
        while self._trail and now - self._trail[0][2] > LASER_FADE:
            self._trail.popleft()

       
        # ink over the picture (black = nothing drawn). OpenCV mask copy is about 8x faster than
        # layer.any(axis=2) + boolean indexing, with the identical result for every palette colour.
        ink = cv2.threshold(cv2.cvtColor(self.layer, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY)[1]
        cv2.copyTo(self.layer, ink, out)

        if self.mode == MODE_SLIDES:
            self._draw_laser(out, now)
        self._draw_toolbar(out)
        if self.menu_open:
            self._draw_menu(out)
        if cursor is not None:
            self._draw_cursor(out, self._smooth, pen_down, self.eraser or erase_now, laser_on)
        return out

    def clear(self):
        self.layer[:] = 0
        self._end_stroke()

    def set_mode(self, mode, announce=True):
        if mode == self.mode:
            return
        self.mode = mode
        self._end_stroke()
        self._reset_hover()
        self._latched = None
        self.menu_open = False
        self._trail.clear()
        if announce:
            self.notice = MODE_NOTICES[mode]

    def toggle_mode(self):
        self.set_mode(MODE_SLIDES if self.mode == MODE_DRAW else MODE_DRAW)

    def filter_events(self, events):
        """Drop the events the current mode does not use (main.py / desktop.py call this)."""
        blocked = ("NEXT_SLIDE", "PREV_SLIDE") if self.mode == MODE_DRAW else ("SNAP",)
        return [e for e in events if e not in blocked]

    @property
    def ui_bottom(self):
        """Lowest pixel row covered by the toolbar (or the open dropdown)."""
        return self._menu["rect"][3] if self.menu_open else TOOLBAR_H

    def handle_key(self, k):
        if ord("1") <= k < ord("1") + NUMBER_KEYS:
            self.color = PALETTE[k - ord("1")][1]
            self.eraser = False
        elif k == ord("["):
            self.thickness = max(MIN_THICK, self.thickness - 2)
        elif k == ord("]"):
            self.thickness = min(MAX_THICK, self.thickness + 2)
        elif k in (ord("e"), ord("E")):
            self.eraser = not self.eraser
        elif k in (ord("w"), ord("W")):
            self.set_mode(MODE_DRAW)
        elif k in (ord("l"), ord("L")):
            self.set_mode(MODE_SLIDES)
        elif k in (ord("m"), ord("M"), 9):                 
            self.toggle_mode()
        else:
            return False
        return True

    @staticmethod
    def _read_state(state):
        cursor = state.get("cursor")
        if cursor is None or state.get("hand_detected") is False:
            return None, False, False
        gesture = str(state.get("gesture", "")).lower()
        drawing = bool(state.get("drawing", state.get("is_drawing", gesture in ("draw", "drawing"))))
        erasing = bool(state.get("erasing", state.get("is_erasing", gesture in ("erase", "erasing"))))
        return cursor, drawing, erasing

    def _smooth_point(self, cursor):
        c = np.array(cursor, dtype=float)
        if self._smooth is None:
            self._smooth = c
        else:
            self._smooth = SMOOTHING * c + (1 - SMOOTHING) * self._smooth
        x, y = int(self._smooth[0]), int(self._smooth[1])
        return x, y

    def _eraser_radius(self):
        return max(20, self.thickness * 4)

    def _stroke(self, x, y, erase):
        pt = (x, y)
        if erase:
            r = self._eraser_radius()
            if self._prev is not None:
                cv2.line(self.layer, self._prev, pt, (0, 0, 0), r * 2)
            cv2.circle(self.layer, pt, r, (0, 0, 0), -1)
        else:
            if self._prev is not None:
                cv2.line(self.layer, self._prev, pt, self.color, self.thickness)
            # round cap / single dot when the stroke starts
            cv2.circle(self.layer, pt, self.thickness // 2, self.color, -1)
        self._prev = pt

    def _end_stroke(self):
        self._prev = None

    def _build_bars(self):
        def bar(spec):
            x, buttons = 10, []
            for item in spec:
                if item is None:                          
                    x += 10
                    continue
                bid, label, width = item
                buttons.append({"id": bid, "label": label, "color": None,
                                "rect": (x, 10, x + width, TOOLBAR_H - 10)})
                x += width + 10
            return buttons

        tabs = [("mode_draw", "DRAW", 100), ("mode_slides", "SLIDES", 100), None]
        return {
            MODE_DRAW: bar(tabs + [("brush", "", 190), ("eraser", "ERASE", 80),
                                   ("clear", "CLEAR", 80), ("save", "SAVE", 80)]),
            MODE_SLIDES: bar(tabs + [("prev", "< PREV", 100), ("next", "NEXT >", 100),
                                     ("save", "SAVE", 80)]),
        }

    @property
    def _buttons(self):
        return self._bars[self.mode]

    def _build_menu(self):
        brush = next(b for b in self._bars[MODE_DRAW] if b["id"] == "brush")
        pad, cell, gap, cols, label_h = 12, 44, 8, 6, 24
        x0 = brush["rect"][0]
        items, labels = [], []

        def grid(prefix, values, top):
            for i, value in enumerate(values):
                row, col = divmod(i, cols)
                x = x0 + pad + col * (cell + gap)
                y = top + row * (cell + gap)
                items.append({"id": f"{prefix}{i}", "value": value, "rect": (x, y, x + cell, y + cell)})
            rows = -(-len(values) // cols)
            return top + rows * (cell + gap) - gap

        y = TOOLBAR_H + pad
        labels.append(("COLOUR", (x0 + pad, y + 14)))
        y = grid("col", [c for _, c in PALETTE], y + label_h) + pad
        labels.append(("STROKE WIDTH", (x0 + pad, y + 14)))
        y = grid("wid", STROKE_WIDTHS, y + label_h)
        rect = (x0, TOOLBAR_H, x0 + 2 * pad + cols * cell + (cols - 1) * gap, y + pad)
        return {"rect": rect, "items": items, "labels": labels, "brush": brush["rect"]}

    @staticmethod
    def _inside(rect, x, y, grow=0):
        x1, y1, x2, y2 = rect
        return x1 - grow <= x <= x2 + grow and y1 - grow <= y <= y2 + grow

    def _in_ui(self, x, y):
        return y < TOOLBAR_H or (self.menu_open and self._inside(self._menu["rect"], x, y))

    def _items(self):
        return (self._menu["items"] if self.menu_open else []) + self._buttons

    def _button_at(self, x, y):
        for b in self._items():
            if self._inside(b["rect"], x, y):
                return b
        return None

    
    def _dwell(self, x, y, now):
        b = self._button_at(x, y)
        if b is None:
            self._reset_hover()
            self._latched = None
            return
        if b["id"] == self._latched:           
            self._hover, self._progress = None, 0.0
            return
        if b["id"] != self._hover:
            self._hover, self._hover_t, self._progress = b["id"], now, 0.0
            return
        self._progress = (now - self._hover_t) / DWELL_SECONDS
        if self._progress >= 1.0:
            self._activate(b["id"])
            self._latched = b["id"]
            self._hover, self._progress = None, 0.0

    def _reset_hover(self):
        self._hover, self._progress = None, 0.0

    def _menu_tick(self, pos, now):
        """Close the dropdown a moment after the cursor leaves it (or the hand disappears)."""
        if not self.menu_open:
            self._menu_out_since = None
            return
        near = pos is not None and (self._inside(self._menu["rect"], *pos, grow=14)
                                    or self._inside(self._menu["brush"], *pos, grow=14))
        if near:
            self._menu_out_since = None
        elif self._menu_out_since is None:
            self._menu_out_since = now
        elif now - self._menu_out_since > MENU_CLOSE_DELAY:
            self.menu_open, self._menu_out_since = False, None

    def _activate(self, bid):
        if bid == "mode_draw":
            self.set_mode(MODE_DRAW)
        elif bid == "mode_slides":
            self.set_mode(MODE_SLIDES)
        elif bid == "brush":
            self.menu_open = not self.menu_open
            self._menu_out_since = None
        elif bid.startswith("col") and bid[3:].isdigit():
            self.color = PALETTE[int(bid[3:])][1]
            self.eraser = False
        elif bid.startswith("wid") and bid[3:].isdigit():
            self.thickness = STROKE_WIDTHS[int(bid[3:])]
        elif bid == "eraser":
            self.eraser = not self.eraser
        elif bid == "clear":
            self.clear_requested = True
        elif bid == "save":
            self.save_requested = True
        elif bid == "prev":
            self.slide_request = -1
        elif bid == "next":
            self.slide_request = 1

    @staticmethod
    def _label(out, text, rect, color, scale=0.6, thick=2):
        x1, y1, x2, y2 = rect
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(out, text, ((x1 + x2 - tw) // 2, (y1 + y2 + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    def _progress_bar(self, out, b):
        if b["id"] == self._hover and self._progress > 0:      # dwell progress bar
            x1, y1, x2, y2 = b["rect"]
            fill = int((x2 - x1) * min(self._progress, 1.0))
            cv2.rectangle(out, (x1, y2 - 6), (x1 + fill, y2), (0, 255, 0), -1)

    def _draw_toolbar(self, out):
        mode_color = MODE_COLORS[self.mode]
        bar = out[:TOOLBAR_H]
        cv2.addWeighted(np.zeros_like(bar), 0.6, bar, 0.4, 0, dst=bar)
        cv2.line(out, (0, TOOLBAR_H - 1), (self.w, TOOLBAR_H - 1), mode_color, 3)   # mode colour

        for b in self._buttons:
            rect = b["rect"]
            x1, y1, x2, y2 = rect
            bid = b["id"]
            if bid.startswith("mode_"):
                tab_mode = bid[5:]
                tab_color = MODE_COLORS[tab_mode]
                if tab_mode == self.mode:
                    cv2.rectangle(out, (x1, y1), (x2, y2), tab_color, -1)
                    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 2)
                    self._label(out, b["label"], rect, (20, 20, 20))
                else:
                    cv2.rectangle(out, (x1, y1), (x2, y2), (55, 55, 55), -1)
                    cv2.rectangle(out, (x1, y1), (x2, y2), tab_color, 1)
                    self._label(out, b["label"], rect, tab_color)
            elif bid == "brush":
                cv2.rectangle(out, (x1, y1), (x2, y2), (70, 70, 70), -1)
                cv2.rectangle(out, (x1, y1), (x2, y2),
                              (255, 255, 255) if self.menu_open else (150, 150, 150),
                              3 if self.menu_open else 1)
                cv2.rectangle(out, (x1 + 8, y1 + 8), (x1 + 42, y2 - 8), self.color, -1)
                cv2.rectangle(out, (x1 + 8, y1 + 8), (x1 + 42, y2 - 8), (255, 255, 255), 1)
                cv2.putText(out, f"{self.thickness}px", (x1 + 54, (y1 + y2) // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cx, cy = x2 - 22, (y1 + y2) // 2
                if self.menu_open:                                  
                    arrow = [(cx - 8, cy + 4), (cx + 8, cy + 4), (cx, cy - 5)]
                else:
                    arrow = [(cx - 8, cy - 4), (cx + 8, cy - 4), (cx, cy + 5)]
                cv2.fillPoly(out, [np.array(arrow, np.int32)], (255, 255, 255), cv2.LINE_AA)
            else:
                cv2.rectangle(out, (x1, y1), (x2, y2), (70, 70, 70), -1)
                selected = (bid == "eraser" and self.eraser)
                cv2.rectangle(out, (x1, y1), (x2, y2),
                              (255, 255, 255) if selected else (150, 150, 150),
                              3 if selected else 1)
                self._label(out, b["label"], rect, (255, 255, 255))
            self._progress_bar(out, b)

        hint_x = self._buttons[-1]["rect"][2] + 25
        for i, line in enumerate(MODE_HINTS[self.mode]):
            if hint_x + 260 < self.w:
                cv2.putText(out, line, (hint_x, 30 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            mode_color if i == 0 else (220, 220, 220), 1, cv2.LINE_AA)

    def _draw_menu(self, out):
        x1, y1, x2, y2 = self._menu["rect"]
        panel = out[y1:y2, x1:x2]
        cv2.addWeighted(np.full_like(panel, 22), 0.85, panel, 0.15, 0, dst=panel)  
        cv2.rectangle(out, (x1, y1), (x2, y2), MODE_COLORS[self.mode], 2)
        for text, origin in self._menu["labels"]:
            cv2.putText(out, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        for it in self._menu["items"]:
            ix1, iy1, ix2, iy2 = it["rect"]
            if it["id"].startswith("col"):
                cv2.rectangle(out, (ix1, iy1), (ix2, iy2), it["value"], -1)
                selected = (it["value"] == self.color and not self.eraser)
            else:
                cv2.rectangle(out, (ix1, iy1), (ix2, iy2), (60, 60, 60), -1)
                width = it["value"]
                cv2.circle(out, ((ix1 + ix2) // 2, iy1 + 18), max(width // 2, 1), self.color, -1, cv2.LINE_AA)
                cv2.putText(out, str(width), (ix1 + 8 if width < 10 else ix1 + 4, iy2 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
                selected = (width == self.thickness)
            cv2.rectangle(out, (ix1, iy1), (ix2, iy2),
                          (255, 255, 255) if selected else (150, 150, 150), 3 if selected else 1)
            self._progress_bar(out, it)

    def _draw_laser(self, out, now):
        pts = list(self._trail)
        segments = []
        for a, b in zip(pts, pts[1:]):
            if b[2] - a[2] > 0.15:                      
                continue
            k = max(0.0, 1.0 - (now - b[2]) / LASER_FADE)
            segments.append((a[:2], b[:2], k))
        for a, b, k in segments:                        
            glow = tuple(int(c * (0.25 + 0.2 * k)) for c in LASER_COLOR)
            cv2.line(out, a, b, glow, max(2, int(2 + 8 * k)) + 8, cv2.LINE_AA)
        for a, b, k in segments:
            core = tuple(int(c * (0.35 + 0.65 * k)) for c in LASER_COLOR)
            cv2.line(out, a, b, core, max(2, int(2 + 8 * k)), cv2.LINE_AA)

    def _draw_cursor(self, out, pos, pen_down, erasing, laser_on=False):
        x, y = int(pos[0]), int(pos[1])
        if self.mode == MODE_SLIDES:
            if laser_on:                                       
                cv2.circle(out, (x, y), 18, tuple(int(c * 0.4) for c in LASER_COLOR), -1, cv2.LINE_AA)
                cv2.circle(out, (x, y), 10, LASER_COLOR, -1, cv2.LINE_AA)
                cv2.circle(out, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(out, (x, y), 12, MODE_COLORS[MODE_SLIDES], 2, cv2.LINE_AA)
        elif erasing:
            cv2.circle(out, (x, y), self._eraser_radius(), (255, 255, 255), 2, cv2.LINE_AA)
        elif pen_down:                                      # pen down: solid dot
            cv2.circle(out, (x, y), self.thickness // 2 + 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (x, y), self.thickness // 2 + 1, self.color, -1, cv2.LINE_AA)
        else:                                               # pen up: hollow ring
            cv2.circle(out, (x, y), self.thickness // 2 + 5, self.color, 2, cv2.LINE_AA)


if __name__ == "__main__":
    W, H = 1280, 720
    canvas = DrawingCanvas(W, H)
    mouse = {"pos": None, "left": False, "right": False}

    def on_mouse(event, x, y, flags, param):
        mouse["pos"] = (x, y)
        mouse["left"] = bool(flags & cv2.EVENT_FLAG_LBUTTON)
        mouse["right"] = bool(flags & cv2.EVENT_FLAG_RBUTTON)

    cv2.namedWindow("canvas demo")
    cv2.setMouseCallback("canvas demo", on_mouse)
    bg = np.full((H, W, 3), 40, np.uint8)

    while True:
        state = {"cursor": mouse["pos"], "drawing": mouse["left"], "erasing": mouse["right"]}
        cv2.imshow("canvas demo", canvas.update(state, bg))
        k = cv2.waitKey(10) & 0xFF
        if k in (27, ord("q")):
            break
        if k == ord("c") or canvas.clear_requested:
            canvas.clear()
            canvas.clear_requested = False
        if canvas.slide_request:
            print("slide request:", canvas.slide_request)
            canvas.slide_request = 0
        if canvas.notice:
            print(canvas.notice)
            canvas.notice = None
        canvas.save_requested = False
        canvas.handle_key(k)
    cv2.destroyAllWindows()
