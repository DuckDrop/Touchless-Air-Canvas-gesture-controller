"""
app_support.py - the small helpers the main loop uses: starting the tracker, canvas and
camera, composing the picture-in-picture slide view, and drawing the HUD text.

Kept apart from main.py so main.py is only the loop, and these are easy to find and tune.
"""

import os
import threading
import time

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
WINDOW = "Air-Canvas Controller"
MODEL_PATH = os.path.join("models", "hand_landmarker.task")


# --------------------------------------------------------------------------- #
#  Loading teammates' modules (or the fallbacks)
# --------------------------------------------------------------------------- #
def load_tracker(force_mouse):
    if not force_mouse:
        try:
            from vision import HandTracker
            try:
                tracker = HandTracker(model_path=MODEL_PATH)
            except TypeError:
                tracker = HandTracker()
            print("[main] Using vision.HandTracker (hand tracking)")
            return tracker, False
        except Exception as e:
            print(f"[main] vision.py not ready ({type(e).__name__}: {e}) -> mouse mode")
    from dev_fallbacks import MouseTracker
    print("[main] Using MouseTracker: left-drag draw, right-drag erase, A/D swipe, F fist")
    return MouseTracker(WINDOW), True


def load_canvas():
    try:
        from canvas import DrawingCanvas
        try:
            canvas = DrawingCanvas(WIDTH, HEIGHT)
        except TypeError:
            canvas = DrawingCanvas()
        print("[main] Using canvas.DrawingCanvas")
        return canvas
    except Exception as e:
        print(f"[main] canvas.py not ready ({type(e).__name__}: {e}) -> fallback canvas")
        from dev_fallbacks import SimpleCanvas
        return SimpleCanvas(WIDTH, HEIGHT)


class LatestFrameCamera:
    """Reads the webcam on its own thread and always hands out the NEWEST frame.

    A plain cv2.VideoCapture.read() returns the oldest queued frame, so any time the main loop is
    slower than the camera the picture falls further and further behind (that is the 'lag').
    """

    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.running = True
        self.ready = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.ready:
                    self.frame = frame
                    self.ready.notify_all()
            else:
                time.sleep(0.02)

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        with self.ready:
            self.ready.wait_for(lambda: self.frame is not None, timeout=0.5)
            frame, self.frame = self.frame, None
        return frame is not None, frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


def _configure(cap, mjpg):
    if mjpg:            # compressed video: many webcams only reach 30 fps at 720p this way
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_camera(index):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for mjpg in (True, False):          # fall back to the driver default if MJPG gives no picture
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            print("[main] No webcam found - using a blank background")
            return None
        _configure(cap, mjpg)
        if any(cap.read()[0] for _ in range(10)):
            print(f"[main] Camera {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} ({'MJPG' if mjpg else 'default format'})")
            return LatestFrameCamera(cap)
        cap.release()
    print("[main] Webcam opened but gave no picture - using a blank background")
    return None


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def get_layer(canvas):
    """Person 2's canvas should keep its drawing in `canvas.layer`
    (an HxWx3 uint8 array where black means 'nothing drawn')."""
    layer = getattr(canvas, "layer", None)
    if isinstance(layer, np.ndarray) and layer.shape[:2] == (HEIGHT, WIDTH):
        return layer
    return None


def clear_canvas(canvas):
    if hasattr(canvas, "clear"):
        canvas.clear()
    elif get_layer(canvas) is not None:
        get_layer(canvas)[:] = 0


def compose_clean(background, layer):
    """Background + strokes, without toolbar / cursor (what goes in the PDF)."""
    out = background.copy()
    mask = layer.any(axis=2)
    out[mask] = layer[mask]
    return out


def picture_in_picture(slide, cam):
    """Show a small webcam view in the bottom-right corner of the slide,
    so the presenter can still see their hand."""
    small = cv2.resize(cam, (256, 144))
    out = slide.copy()
    y0, x0 = HEIGHT - 144 - 12, WIDTH - 256 - 12
    out[y0:y0 + 144, x0:x0 + 256] = small
    cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + 256, y0 + 144), (255, 255, 255), 1)
    return out


def draw_hud(frame, deck, keys, actions, state, message, flash_until, mouse_mode):
    now = time.time()
    # bottom status bar
    cv2.rectangle(frame, (0, HEIGHT - 34), (WIDTH, HEIGHT), (0, 0, 0), -1)
    parts = [deck.label(),
             "OS keys: ON" if keys.enabled else "OS keys: off (K)",
             "MOUSE MODE" if mouse_mode else "HAND MODE"]
    cv2.putText(frame, "   |   ".join(parts), (12, HEIGHT - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    if message and now < message[1]:
        (tw, _), _ = cv2.getTextSize(message[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(frame, message[0], (WIDTH - tw - 12, HEIGHT - 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)

    # "hold fist to save" progress ring around the cursor
    p = actions.fist_progress
    if p > 0 and state.get("cursor"):
        cv2.ellipse(frame, tuple(map(int, state["cursor"])), (40, 40), -90, 0, int(360 * p),
                    (0, 255, 0), 4, cv2.LINE_AA)

    # green border flash after a save
    if now < flash_until:
        cv2.rectangle(frame, (0, 0), (WIDTH - 1, HEIGHT - 1), (0, 255, 0), 14)
