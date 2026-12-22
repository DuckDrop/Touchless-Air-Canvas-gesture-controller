import glob
import math
import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
SLIDES_DIR = os.path.join(BASE_DIR, "slides")
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
DETECT_W = 480
MIN_DETECT_CONF = 0.75     # was 0.6: raise it if something that is not a hand still gets picked up
MIN_PRESENCE_CONF = 0.65   # was 0.5
MIN_TRACK_CONF = 0.65      # was 0.5
MIN_HAND_SCORE = 0.80      # reject a result whose handedness score is below this

MIN_CUTOFF = 1.5
BETA = 0.06
FAST_SWITCH = 2
SLOW_SWITCH = 3
LOST_GRACE = 0.20
HOLD_TIME = {"NEXT": 0.35, "PREV": 0.35, "COLOR": 0.40,
             "UNDO": 0.40, "CLEAR": 0.0}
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


# def distance is basically yk used to find the euceledian distance between two points with the 0 being the x variable and b the y varaible using math.hypot to basically calculate their hypotenuese
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# this function is basically used to calculate the cos angle by finding the eucludian distance of v1 and v2 clamping it between -1 and 1 so the float point rounding never breaks
def angle(a, b, c):
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*v1) * math.hypot(*v2)
    if norm == 0:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


# starting by yk defining each variable here ou shi pts means points of the entire 21 point network where the yk 0 is basically the wrist point (i will attach the labelled hand network seperately) mcp is the base knuckle where the finger yk meets ur palm area i will label that for each finger)
# mcp is as i defined before (holy nerd) 5 for ur index 9 for the middle finger (ganda bacha) 13 for finger next to middle finger 17 for pinky and pip is the middle joint and tip is the like yk tip of finger
#(6 for index, 10 for middle, 14 for ring, 18 for pinky) pips
#(8 for index, 12 for middle, 16 for ring, 20 for pinky) tips
def finger_up(pts, mcp, pip, tip):
    return (angle(pts[mcp], pts[pip], pts[tip]) > 155
            and dist(pts[tip], pts[0]) > dist(pts[pip], pts[0]))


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


# all the code till here is completely AND utterly based on the the functions that were defined and mentioned based on the angle etc of the fingers and what not using the libraries MULTIPIPE AND MATH to calculate distance and the cos angle
#from now on we will use the cv2 library for the camera


class Camera:

    def __init__(self, index=0):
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


class HandTracker:
    # face_model_path is accepted (and ignored) so vision.py can create this class the same
    # way it would the newer tracker; this version has no face filter.
    def __init__(self, model_path, face_model_path=None):
        self.lock = threading.Lock()
        self.seq, self.hand, self.t, self.last_ts = 0, None, 0.0, -1
        self.fps, self._last_result = 0.0, time.monotonic()
        self.note = ""
        self.start = time.monotonic()
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            # stricter than the defaults so a shirt, face or curtain is not mistaken for a hand
            min_hand_detection_confidence=MIN_DETECT_CONF,
            min_hand_presence_confidence=MIN_PRESENCE_CONF,
            min_tracking_confidence=MIN_TRACK_CONF,
            result_callback=self._on_result,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def _on_result(self, result, image, timestamp_ms):
        hand = None
        if result.hand_landmarks:
            hand = np.array([(p.x, p.y) for p in result.hand_landmarks[0]])
            try:                                    # the model's own "is this a hand" score
                if result.handedness[0][0].score < MIN_HAND_SCORE:
                    hand = None
            except (AttributeError, IndexError, TypeError):
                pass
        now = time.monotonic()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self._last_result, 1e-3)
        self._last_result = now
        with self.lock:
            self.seq, self.hand, self.t = self.seq + 1, hand, now

    def submit(self, frame):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (DETECT_W, DETECT_W * h // w))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.last_ts = max(self.last_ts + 1,
                           int((time.monotonic() - self.start) * 1000))
        self.landmarker.detect_async(image, self.last_ts)

    def latest(self):
        """(result counter, hand or None, time the result arrived)."""
        with self.lock:
            return self.seq, self.hand, self.t

    def close(self):
        self.landmarker.close()


class LandmarkSmoother:
    def __init__(self):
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
        a = self._alpha(MIN_CUTOFF + BETA * speed, dt)
        self.x = a * points + (1 - a) * self.x
        self.t = t
        return self.x


class GestureStabilizer:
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
        if self.count >= needed:
            self.stable = raw
        return self.stable


class HoldTrigger:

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
        self.mode, self.fps, self.last_frame = "NO HAND", 0.0, time.monotonic()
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

        tip = pts[8]
        rubber = tuple(sum(pts[i][k] for i in (8, 12, 16)) // 3
                       for k in (0, 1))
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
                    slide.curve(self.anchor, self.pen, middle,
                                COLORS[self.color])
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
        return self.pts, self.state

    def show(self, frame, state):
        now = time.monotonic()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_frame, 1e-3)
        self.last_frame = now
        view = self.deck.render(frame)
        if self.pen is not None:
            cv2.line(view, self.anchor, self.pen, COLORS[self.color],
                     BRUSH, cv2.LINE_AA)
        mode = "NO HAND"
        if state:
            mode, cursor, size, progress = state
            draw_cursor(view, mode, cursor, size, progress, COLORS[self.color])
        draw_status(view, self, mode, self.fps)
        self.view = view
        return view

    def key(self, key):
        keys = {ord("n"): "NEXT", ord("p"): "PREV",
                ord("z"): "UNDO", ord("c"): "CLEAR"}
        if key in keys:
            self.act(keys[key])
        if key == ord("s") and self.view is not None:
            cv2.imwrite(f"slide_{self.deck.index + 1}.png", self.view)


def draw_cursor(view, mode, cursor, size, progress, color):
    cv2.circle(view, cursor, size, color if mode == "DRAW" else (255, 255, 255), 2)
    if progress > 0:
        cv2.ellipse(view, cursor, (28, 28), -90, 0, int(360 * progress),
                    (0, 255, 255), 5)


def draw_status(view, app, mode, fps):
    text = (f"{mode}   Slide {app.deck.index + 1}/{len(app.deck.slides)}"
            f"   FPS {fps:.0f}")
    cv2.rectangle(view, (0, 0), (560, 50), (30, 30, 30), -1)
    cv2.circle(view, (25, 25), 13, COLORS[app.color], -1)
    cv2.putText(view, text, (50, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2, cv2.LINE_AA)


def draw_skeleton(view, pts):
    for a, b in HAND_CONNECTIONS:
        cv2.line(view, pts[a], pts[b], (255, 255, 255), 2)
    for point in pts:
        cv2.circle(view, point, 4, (0, 255, 0), -1)


def main():
    if not os.path.isfile(MODEL_PATH):
        print(f"Error: model file not found at {MODEL_PATH}")
        return

    cap = Camera(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not open camera (try changing CAMERA_INDEX to 1 or 2).")
        return

    tracker = HandTracker(MODEL_PATH)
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

            img = cv2.flip(img, 1)
            h, w = img.shape[:2]
            app = app or AirCanvas(w, h)

            pts, state = app.step(img, tracker)
            if pts:
                draw_skeleton(img, pts)

            cv2.imshow("Air Canvas Vision", app.show(img, state))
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
