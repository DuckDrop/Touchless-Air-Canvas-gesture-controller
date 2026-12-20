import glob
import math
import os
import threading
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
# ----------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
# optional: if this file exists, hands overlapping a detected face are rejected
FACE_MODEL_PATH = os.path.join(BASE_DIR, "models", "blaze_face_short_range.tflite")
SLIDES_DIR = os.path.join(BASE_DIR, "slides")

# ----------------------------------------------------------------- camera / detection
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
DETECT_W = 640            # size the tracker sees (it runs on its own thread, so this is cheap)
FACE_EVERY = 4            # run the face detector every Nth processed frame

# ----------------------------------------------------------------- hand-vs-face filtering
HAND_DET_CONF = 0.75
HAND_PRES_CONF = 0.65
HAND_TRACK_CONF = 0.6
MIN_HANDEDNESS = 0.85
FACE_IOU_REJECT = 0.45
REJECTS_BEFORE_RESET = 8
DEBUG_FILTER = False      # True prints score / palm ratio so you can tune the limits

# ----------------------------------------------------------------- smoothing
MIN_CUTOFF = 1.5          # all landmarks (gesture classification)
TIP_CUTOFF = 3.5          # index fingertip: less smoothing = less drawing lag
BETA = 0.06
TIP = 8

# ----------------------------------------------------------------- gestures
FAST_SWITCH = 2
SLOW_SWITCH = 3
LEAVE_DRAW = 3            # frames needed to leave DRAW: stops strokes breaking on a flicker
LOST_GRACE = 0.20
HOLD_TIME = {"NEXT": 0.35, "PREV": 0.35, "COLOR": 0.40,
             "UNDO": 0.40, "CLEAR": 0.30}
FINGER_ANGLE = 150
FINGER_MARGIN = 1.03

# ----------------------------------------------------------------- drawing
BRUSH = 7
MAX_UNDO = 20
COLORS = [(255, 0, 255), (0, 255, 255), (0, 255, 0), (255, 128, 0), (0, 0, 255)]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# ================================================================= geometry
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle(a, b, c):
    """Angle at b (degrees) between segments b->a and b->c."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*v1) * math.hypot(*v2)
    if norm == 0:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def finger_up(pts, mcp, pip, tip):
    return (angle(pts[mcp], pts[pip], pts[tip]) > FINGER_ANGLE
            and dist(pts[tip], pts[0]) > FINGER_MARGIN * dist(pts[pip], pts[0]))


def thumb_up(pts):
    palm = dist(pts[0], pts[9])
    return (angle(pts[2], pts[3], pts[4]) > 145
            and dist(pts[4], pts[17]) > dist(pts[3], pts[17])
            and dist(pts[4], pts[5]) > 0.55 * palm)


def straightness(pts, a, b, c, d):
    length = dist(pts[a], pts[b]) + dist(pts[b], pts[c]) + dist(pts[c], pts[d])
    return dist(pts[a], pts[d]) / length if length else 0.0


def c_direction(pts):
    palm = dist(pts[0], pts[9])
    if palm == 0:
        return 0
    direction = 1 if pts[8][0] > pts[5][0] else -1

    reaches = ((pts[8][0] - pts[5][0]) * direction > 0.35 * palm
               and (pts[12][0] - pts[9][0]) * direction > 0.30 * palm
               and (pts[4][0] - pts[2][0]) * direction > 0.25 * palm)
    gap_y = pts[4][1] - pts[8][1]
    gap_x = abs(pts[4][0] - pts[8][0])
    mouth = 0.40 * palm < gap_y < 1.70 * palm and gap_y > gap_x
    curved = (0.55 < straightness(pts, 5, 6, 7, 8) < 0.96
              and 0.55 < straightness(pts, 9, 10, 11, 12) < 0.97)
    return direction if reaches and mouth and curved else 0


def classify(pts):
    direction = c_direction(pts)
    if direction:
        return "NEXT" if direction > 0 else "PREV"

    index = finger_up(pts, 5, 6, 8)
    middle = finger_up(pts, 9, 10, 12)
    ring = finger_up(pts, 13, 14, 16)
    pinky = finger_up(pts, 17, 18, 20)
    fingers = (index, middle, ring, pinky)
    thumb = thumb_up(pts)

    if all(fingers) and thumb:
        return "CLEAR"
    if fingers == (True, False, False, False):
        return "DRAW"
    if fingers == (True, True, False, False):
        return "HOVER"
    if fingers == (True, True, True, False):
        return "ERASE"
    if fingers == (False, False, False, True):
        return "COLOR" if thumb else "UNDO"
    if not any(fingers):
        return "IDLE"
    return "HOVER"


def box_iou(a, b):
    """IoU of two (x0, y0, x1, y1) boxes."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ================================================================= camera
class Camera:
    """Reads frames on a background thread so the main loop never waits on the webcam."""

    def __init__(self, index=0):
        self.cap = None
        # DirectShow is usually lower latency on Windows; fall back to the default backend
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                self.cap = cap
                break
            cap.release()
        if self.cap is None:
            self.cap = cv2.VideoCapture(index)

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ready = threading.Condition()
        self.frame, self.running = None, self.cap.isOpened()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        if self.running:
            self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.ready:
                    self.frame = frame
                    self.ready.notify()
            else:
                time.sleep(0.04)

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        with self.ready:
            self.ready.wait_for(lambda: self.frame is not None, timeout=0.5)
            frame, self.frame = self.frame, None
        return frame is not None, frame

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1)
        self.cap.release()


# ================================================================= tracking
class HandTracker:
    """Runs MediaPipe on its own thread so the display loop never waits on it.

    The main loop calls submit(frame) (instant) and latest() (instant). The worker
    always grabs the newest frame, so slow frames are skipped instead of queueing up.
    """

    def __init__(self, model_path, face_model_path=None):
        self.model_path = model_path
        self.lock = threading.Lock()
        self.seq, self.hand, self.t = 0, None, 0.0
        self.fps = 0.0

        # worker-thread state
        self.start = time.monotonic()
        self.last_ts = -1
        self.last_done = self.start
        self.frame_no = 0
        self.aspect = FRAME_W / FRAME_H
        self.faces = []                 # normalized (x0, y0, x1, y1) boxes
        self.rejects = 0

        self.face_detector = None
        if face_model_path and os.path.isfile(face_model_path):
            self.face_detector = mp_vision.FaceDetector.create_from_options(
                mp_vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=face_model_path),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    min_detection_confidence=0.6,
                )
            )
        self.landmarker = self._build()

        self.cv = threading.Condition()
        self.pending, self.alive = None, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _build(self):
        return mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=HAND_DET_CONF,
                min_hand_presence_confidence=HAND_PRES_CONF,
                min_tracking_confidence=HAND_TRACK_CONF,
            )
        )

    # ---- validation (worker thread) ---------------------------------------
    def _plausible(self, p):
        """Does this set of 21 points look like a real hand (and not a face)?"""
        q = p * np.array([self.aspect, 1.0])
        palm_len = np.linalg.norm(q[0] - q[9])
        palm_wid = np.linalg.norm(q[5] - q[17])
        if palm_len == 0:
            return False, 0.0
        ratio = palm_wid / palm_len
        span = q.max(axis=0) - q.min(axis=0)
        ok = (0.4 < ratio < 1.3
              and 0.04 < palm_len < 0.45
              and max(span) < 1.6)
        return ok, ratio

    def _on_face(self, p):
        box = (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
        return any(box_iou(box, f) > FACE_IOU_REJECT for f in self.faces)

    def _evaluate(self, result):
        if not result.hand_landmarks:
            self.rejects = 0
            return None
        pts = np.array([(p.x, p.y) for p in result.hand_landmarks[0]])
        score = result.handedness[0][0].score
        plausible, ratio = self._plausible(pts)
        if DEBUG_FILTER:
            print(f"score={score:.2f} palm_ratio={ratio:.2f} plausible={plausible}")
        if score >= MIN_HANDEDNESS and plausible and not self._on_face(pts):
            self.rejects = 0
            return pts
        self.rejects += 1
        return None

    def _update_faces(self, image, size):
        h, w = size[:2]
        boxes = []
        for det in self.face_detector.detect(image).detections:
            b = det.bounding_box
            pad = 0.1
            boxes.append(((b.origin_x - pad * b.width) / w,
                          (b.origin_y - pad * b.height) / h,
                          (b.origin_x + (1 + pad) * b.width) / w,
                          (b.origin_y + (1 + pad) * b.height) / h))
        self.faces = boxes

    # ---- worker loop ---------------------------------------------------------
    def _process(self, frame):
        h, w = frame.shape[:2]
        self.aspect = w / h
        small = cv2.resize(frame, (DETECT_W, DETECT_W * h // w))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self.frame_no += 1
        if self.face_detector and self.frame_no % FACE_EVERY == 1:
            self._update_faces(image, small.shape)

        self.last_ts = max(self.last_ts + 1,
                           int((time.monotonic() - self.start) * 1000))
        hand = self._evaluate(self.landmarker.detect_for_video(image, self.last_ts))

        # stuck on something that is not a hand: start from a clean tracker
        if self.rejects >= REJECTS_BEFORE_RESET:
            self.rejects = 0
            self.landmarker.close()
            self.landmarker = self._build()

        now = time.monotonic()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_done, 1e-3)
        self.last_done = now
        with self.lock:
            self.seq, self.hand, self.t = self.seq + 1, hand, now

    def _loop(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending is not None or not self.alive)
                if not self.alive:
                    return
                frame, self.pending = self.pending, None
            try:
                self._process(frame)
            except Exception as exc:        # keep running; one bad frame must not kill tracking
                print(f"tracker error: {exc}")
                time.sleep(0.01)

    # ---- API for the main thread (both are instant) ----------------------------
    def submit(self, frame):
        with self.cv:
            self.pending = frame            # overwrites any older unprocessed frame
            self.cv.notify()

    def latest(self):
        with self.lock:
            return self.seq, self.hand, self.t

    def close(self):
        with self.cv:
            self.alive = False
            self.cv.notify()
        self.thread.join(timeout=2)
        self.landmarker.close()
        if self.face_detector:
            self.face_detector.close()


class LandmarkSmoother:
    """One Euro filter. The index fingertip gets a higher cutoff (less lag)."""

    def __init__(self):
        self.cutoff = np.full((21, 1), MIN_CUTOFF)
        self.cutoff[TIP] = TIP_CUTOFF
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))

    def __call__(self, points, t):
        if self.x is None:
            self.x, self.dx, self.t = points, np.zeros_like(points), t
            return self.x
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(1.0, dt)
        self.dx = a_d * (points - self.x) / dt + (1 - a_d) * self.dx
        speed = np.linalg.norm(self.dx, axis=1, keepdims=True)
        a = self._alpha(self.cutoff + BETA * speed, dt)
        self.x = a * points + (1 - a) * self.x
        self.t = t
        return self.x


class GestureStabilizer:
    """A gesture must be seen N results in a row before it counts."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.stable = self.candidate = "IDLE"
        self.count = 0

    def update(self, raw):
        if raw != self.candidate:
            self.candidate, self.count = raw, 0
        self.count += 1
        needed = FAST_SWITCH if raw in ("DRAW", "HOVER", "CLEAR") else SLOW_SWITCH
        if self.stable == "DRAW" and raw != "DRAW":
            needed = max(needed, LEAVE_DRAW)
        if self.count >= needed:
            self.stable = raw
        return self.stable


class HoldTrigger:
    """Fires an action once a gesture has been held long enough."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.gesture, self.start, self.fired = None, 0.0, False

    def update(self, gesture, t):
        if gesture != self.gesture:
            self.gesture, self.start, self.fired = gesture, t, False
        if gesture not in HOLD_TIME or self.fired:
            return None, 0.0
        hold = HOLD_TIME[gesture]
        progress = min(1.0, (t - self.start) / hold) if hold else 1.0
        if progress >= 1.0:
            self.fired = True
            return gesture, 1.0
        return None, progress


# ================================================================= slides
class Slide:
    def __init__(self, w, h, background=None):
        self.background = background
        self.ink = np.zeros((h, w, 3), np.uint8)
        self.mask = np.zeros((h, w), np.uint8)
        self.history = []

    def snapshot(self):
        self.history.append((self.ink.copy(), self.mask.copy()))
        del self.history[:-MAX_UNDO]

    def undo(self):
        if self.history:
            self.ink, self.mask = self.history.pop()

    def line(self, a, b, color):
        cv2.line(self.ink, a, b, color, BRUSH, cv2.LINE_AA)
        cv2.line(self.mask, a, b, 255, BRUSH, cv2.LINE_AA)

    def curve(self, start, control, end, color):
        steps = np.linspace(0, 1, 12)[:, None]
        points = ((1 - steps) ** 2 * np.array(start, float)
                  + 2 * (1 - steps) * steps * np.array(control, float)
                  + steps ** 2 * np.array(end, float))
        points = [np.round(points).astype(np.int32)]
        cv2.polylines(self.ink, points, False, color, BRUSH, cv2.LINE_AA)
        cv2.polylines(self.mask, points, False, 255, BRUSH, cv2.LINE_AA)

    def erase(self, a, b, radius):
        for layer, value in ((self.ink, (0, 0, 0)), (self.mask, 0)):
            cv2.line(layer, a, b, value, radius * 2)

    def clear(self):
        if self.mask.any():
            self.snapshot()
            self.ink[:] = 0
            self.mask[:] = 0


class Deck:
    def __init__(self, w, h, folder=SLIDES_DIR):
        self.w, self.h, self.index = w, h, 0
        images = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(folder, "*")))]
        self.slides = [Slide(w, h, self._fit(i)) for i in images if i is not None]
        self.from_images = bool(self.slides)
        if not self.slides:
            self.slides = [Slide(w, h)]

    def _fit(self, img):
        scale = min(self.w / img.shape[1], self.h / img.shape[0])
        new_w, new_h = int(img.shape[1] * scale), int(img.shape[0] * scale)
        board = np.full((self.h, self.w, 3), 255, np.uint8)
        x, y = (self.w - new_w) // 2, (self.h - new_h) // 2
        board[y:y + new_h, x:x + new_w] = cv2.resize(img, (new_w, new_h))
        return board

    @property
    def current(self):
        return self.slides[self.index]

    def next(self):
        if self.index == len(self.slides) - 1 and not self.from_images:
            self.slides.append(Slide(self.w, self.h))
        self.index = min(self.index + 1, len(self.slides) - 1)

    def previous(self):
        self.index = max(self.index - 1, 0)

    def render(self, camera_frame):
        slide = self.current
        if slide.background is None:
            view = camera_frame.copy()
        else:
            view = slide.background.copy()
            small = cv2.resize(camera_frame, (self.w // 5, self.h // 5))
            view[-small.shape[0]:, -small.shape[1]:] = small
        cv2.copyTo(slide.ink, slide.mask, view)
        return view


# ================================================================= app
class AirCanvas:
    def __init__(self, w, h):
        self.deck = Deck(w, h)
        self.color = 0
        self.size = np.array([w, h], float)
        self.smoother = LandmarkSmoother()
        self.stabilizer = GestureStabilizer()
        self.trigger = HoldTrigger()
        self.seen, self.pts, self.state = 0, None, None
        self.anchor = None
        self.last_seen = 0.0
        self.fps, self.last_frame = 0.0, time.monotonic()
        self.view = None
        self.pen = self.rubber = None

    def lift(self):
        if self.pen is not None:
            self.deck.current.line(self.anchor, self.pen, COLORS[self.color])
        self.pen = self.rubber = None

    def act(self, action):
        self.lift()
        if action == "NEXT":
            self.deck.next()
        elif action == "PREV":
            self.deck.previous()
        elif action == "COLOR":
            self.color = (self.color + 1) % len(COLORS)
        elif action == "UNDO":
            self.deck.current.undo()
        elif action == "CLEAR":
            self.deck.current.clear()

    def no_hand(self, t):
        if t - self.last_seen > LOST_GRACE:
            self.lift()
            self.stabilizer.reset()
            self.trigger.reset()
            self.smoother.reset()
            self.pts = self.state = None

    def hand(self, pts, t):
        self.last_seen = t
        raw = classify(pts)
        mode = self.stabilizer.update(raw)

        tip = pts[TIP]
        rubber = tuple(sum(pts[i][k] for i in (8, 12, 16)) // 3 for k in (0, 1))
        radius = max(25, int(dist(pts[0], pts[9]) * 0.45))

        action, progress = self.trigger.update(mode, t)
        if action:
            self.act(action)

        slide = self.deck.current
        cursor, size = tip, 10

        if mode == "DRAW":
            self.rubber = None
            if raw == "DRAW":
                if self.pen is None:
                    slide.snapshot()
                    self.pen = self.anchor = tip
                    slide.line(tip, tip, COLORS[self.color])
                else:
                    middle = ((self.pen[0] + tip[0]) // 2,
                              (self.pen[1] + tip[1]) // 2)
                    slide.curve(self.anchor, self.pen, middle, COLORS[self.color])
                    self.anchor, self.pen = middle, tip
        elif mode == "ERASE":
            if self.pen is not None:
                self.lift()
            cursor, size = rubber, radius
            if raw == "ERASE":
                if self.rubber is None:
                    slide.snapshot()
                    self.rubber = rubber
                slide.erase(self.rubber, rubber, radius)
                self.rubber = rubber
        else:
            self.lift()
            if mode == "CLEAR":
                cursor, size = pts[9], radius

        return mode, cursor, size, progress

    def step(self, frame, tracker):
        tracker.submit(frame)
        seq, hand, t = tracker.latest()
        if seq != self.seen:
            self.seen = seq
            if hand is None:
                self.no_hand(t)
            else:
                smooth = self.smoother(hand * self.size, t)
                self.pts = [(int(round(x)), int(round(y))) for x, y in smooth]
                self.state = self.hand(self.pts, t)
        elif self.state is not None:
            # tracker went quiet: don't leave a stroke hanging forever
            now = time.monotonic()
            if now - self.last_seen > 0.5:
                self.no_hand(now)
        return self.pts, self.state

    def show(self, frame, pts, state, det_fps):
        now = time.monotonic()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_frame, 1e-3)
        self.last_frame = now

        view = self.deck.render(frame)
        mode = "NO HAND"
        if state:
            mode, cursor, size, progress = state
            if self.pen is not None:
                # live stroke runs all the way to the fingertip, so it never trails behind
                path = np.array([self.anchor, self.pen, cursor], np.int32)
                cv2.polylines(view, [path], False, COLORS[self.color],
                              BRUSH, cv2.LINE_AA)
            if pts:
                draw_skeleton(view, pts)
            draw_cursor(view, mode, cursor, size, progress, COLORS[self.color])
        draw_status(view, self, mode, self.fps, det_fps)
        self.view = view
        return view

    def key(self, key):
        keys = {ord("n"): "NEXT", ord("p"): "PREV",
                ord("z"): "UNDO", ord("c"): "CLEAR"}
        if key in keys:
            self.act(keys[key])
        if key == ord("s") and self.view is not None:
            cv2.imwrite(f"slide_{self.deck.index + 1}.png", self.view)


# ================================================================= drawing helpers
def draw_cursor(view, mode, cursor, size, progress, color):
    cv2.circle(view, cursor, size, color if mode == "DRAW" else (255, 255, 255), 2)
    if progress > 0:
        cv2.ellipse(view, cursor, (28, 28), -90, 0, int(360 * progress),
                    (0, 255, 255), 5)


def draw_status(view, app, mode, fps, det_fps):
    text = (f"{mode}   Slide {app.deck.index + 1}/{len(app.deck.slides)}"
            f"   FPS {fps:.0f}   DET {det_fps:.0f}")
    cv2.rectangle(view, (0, 0), (640, 50), (30, 30, 30), -1)
    cv2.circle(view, (25, 25), 13, COLORS[app.color], -1)
    cv2.putText(view, text, (50, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2, cv2.LINE_AA)


def draw_skeleton(view, pts):
    for a, b in HAND_CONNECTIONS:
        cv2.line(view, pts[a], pts[b], (255, 255, 255), 2)
    for point in pts:
        cv2.circle(view, point, 4, (0, 255, 0), -1)


# ================================================================= main
def main():
    if not os.path.isfile(MODEL_PATH):
        print(f"Error: model file not found at {MODEL_PATH}")
        return

    cap = Camera(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not open camera (try changing CAMERA_INDEX to 1 or 2).")
        return

    tracker = HandTracker(MODEL_PATH, FACE_MODEL_PATH)
    if tracker.face_detector is None:
        print("Note: face model not found, running without face exclusion "
              "(put blaze_face_short_range.tflite in the models folder).")
    app = None
    failures = 0

    try:
        while True:
            success, img = cap.read()
            if not success:
                failures += 1
                if failures >= 10:
                    print("image was not read")
                    break
                continue
            failures = 0

            img = cv2.flip(img, 1)          # new array; nothing draws on it after submit
            h, w = img.shape[:2]
            app = app or AirCanvas(w, h)

            pts, state = app.step(img, tracker)
            cv2.imshow("Air Canvas Vision", app.show(img, pts, state, tracker.fps))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            app.key(key)
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
