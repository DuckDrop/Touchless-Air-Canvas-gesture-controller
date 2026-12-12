"""
canvas.py  -  Ibrahim's module. Drawing surface, toolbar and cursor.
Keyboard shortcuts
    1-6 pick colour    [ / ]  thinner / thicker    E  toggle eraser     v for full screen

"""

import time

import cv2
import numpy as np

TOOLBAR_H = 70
DWELL_SECONDS = 0.7
MIN_THICK, MAX_THICK = 2, 30
SMOOTHING = 0.6          

# Black is reserved for "nothing drawn", so it is not in the palette.
PALETTE = [
    ("red",    (0, 0, 255)),
    ("green",  (0, 200, 0)),
    ("blue",   (255, 90, 0)),
    ("yellow", (0, 230, 255)),
    ("white",  (255, 255, 255)),
    ("purple", (200, 0, 200)),
]


class DrawingCanvas:
    def __init__(self, width=1280, height=720):
        self.w, self.h = width, height
        self.layer = np.zeros((height, width, 3), np.uint8)

        self.color = PALETTE[0][1]
        self.thickness = 6
        self.eraser = False

        self.save_requested = False
        self.clear_requested = False

        self._prev = None            
        self._smooth = None          
        self._hover = None           
        self._hover_t = 0.0
        self._latched = None        
        self._progress = 0.0

        self._buttons = self._build_buttons()

    def update(self, state, frame):
        now = time.time()
        out = frame.copy()
        if out.shape[:2] != (self.h, self.w):
            out = cv2.resize(out, (self.w, self.h))

        cursor, drawing, erasing = self._read_state(state)
        pen_down = False
        erase_now = False

        if cursor is None:                       
            self._end_stroke()
            self._reset_hover()
            self._smooth = None
        else:
            x, y = self._smooth_point(cursor)
            if y < TOOLBAR_H:                    
                self._end_stroke()
                self._dwell(x, y, now)
            else:
                self._reset_hover()
                erase_now = erasing or (self.eraser and drawing)
                pen_down = drawing or erasing
                if pen_down:
                    self._stroke(x, y, erase_now)
                else:
                    self._end_stroke()

       
        mask = self.layer.any(axis=2)
        out[mask] = self.layer[mask]

        self._draw_toolbar(out)
        if cursor is not None:
            self._draw_cursor(out, self._smooth, pen_down, self.eraser or erase_now)
        return out

    def clear(self):
        self.layer[:] = 0
        self._end_stroke()

    def handle_key(self, k):
        if ord("1") <= k < ord("1") + len(PALETTE):
            self.color = PALETTE[k - ord("1")][1]
            self.eraser = False
        elif k == ord("["):
            self.thickness = max(MIN_THICK, self.thickness - 2)
        elif k == ord("]"):
            self.thickness = min(MAX_THICK, self.thickness + 2)
        elif k in (ord("e"), ord("E")):
            self.eraser = not self.eraser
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
            
            cv2.circle(self.layer, pt, self.thickness // 2, self.color, -1)
        self._prev = pt

    def _end_stroke(self):
        self._prev = None

  
    def _build_buttons(self):
        bw, gap, x = 80, 10, 10
        items = [(f"color{i}", "", col) for i, (_, col) in enumerate(PALETTE)]
        items += [("eraser", "ERASE", None), ("thin", "-", None), ("thick", "+", None),
                  ("clear", "CLEAR", None), ("save", "SAVE", None)]
        buttons = []
        for bid, label, col in items:
            buttons.append({"id": bid, "label": label, "color": col,
                            "rect": (x, 10, x + bw, TOOLBAR_H - 10)})
            x += bw + gap
        return buttons

    def _button_at(self, x, y):
        for b in self._buttons:
            x1, y1, x2, y2 = b["rect"]
            if x1 <= x <= x2 and y1 <= y <= y2:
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

    def _activate(self, bid):
        if bid.startswith("color"):
            self.color = PALETTE[int(bid[5:])][1]
            self.eraser = False
        elif bid == "eraser":
            self.eraser = not self.eraser
        elif bid == "thin":
            self.thickness = max(MIN_THICK, self.thickness - 2)
        elif bid == "thick":
            self.thickness = min(MAX_THICK, self.thickness + 2)
        elif bid == "clear":
            self.clear_requested = True
        elif bid == "save":
            self.save_requested = True

    def _draw_toolbar(self, out):
        bar = out[:TOOLBAR_H]
        cv2.addWeighted(np.zeros_like(bar), 0.6, bar, 0.4, 0, dst=bar)

        for b in self._buttons:
            x1, y1, x2, y2 = b["rect"]
            if b["color"] is not None:
                cv2.rectangle(out, (x1, y1), (x2, y2), b["color"], -1)
                selected = (b["color"] == self.color and not self.eraser)
            else:
                cv2.rectangle(out, (x1, y1), (x2, y2), (70, 70, 70), -1)
                selected = (b["id"] == "eraser" and self.eraser)
            cv2.rectangle(out, (x1, y1), (x2, y2),
                          (255, 255, 255) if selected else (150, 150, 150),
                          3 if selected else 1)

            if b["label"]:
                (tw, th), _ = cv2.getTextSize(b["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.putText(out, b["label"],
                            ((x1 + x2 - tw) // 2, (y1 + y2 + th) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            if b["id"] == self._hover and self._progress > 0:     
                fill = int((x2 - x1) * min(self._progress, 1.0))
                cv2.rectangle(out, (x1, y2 - 6), (x1 + fill, y2), (0, 255, 0), -1)

        
        px = self._buttons[-1]["rect"][2] + 50
        if px + 60 < self.w:
            cv2.circle(out, (px, TOOLBAR_H // 2), max(self.thickness // 2, 1), self.color, -1)
            cv2.putText(out, f"{self.thickness}px", (px + 25, TOOLBAR_H // 2 + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    def _draw_cursor(self, out, pos, pen_down, erasing):
        x, y = int(pos[0]), int(pos[1])
        if erasing:
            cv2.circle(out, (x, y), self._eraser_radius(), (255, 255, 255), 2, cv2.LINE_AA)
        elif pen_down:                                      
            cv2.circle(out, (x, y), self.thickness // 2 + 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (x, y), self.thickness // 2 + 1, self.color, -1, cv2.LINE_AA)
        else:                                              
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
        canvas.save_requested = False
        canvas.handle_key(k)
    cv2.destroyAllWindows()
