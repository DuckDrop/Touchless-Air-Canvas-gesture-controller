import atexit
import math
import os
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

import compvision
from compvision import HAND_CONNECTIONS, LandmarkSmoother, classify, dist
from compvision import HandTracker as LandmarkStream

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join("models", "hand_landmarker.task")
FACE_MODEL = os.path.join(BASE_DIR, "models", "blaze_face_short_range.tflite")

DEBUG_SWIPE = False
DEBUG_POSE = False          # True prints every pose change (slow in a Windows terminal if it flickers)
ACQUIRE_RESULTS = 3         # results in a row before a NEW hand is accepted
MIN_PALM, MAX_PALM = 0.05, 0.65     # wrist->middle knuckle as a fraction of the frame height
REVERSE_SLIDES = False
LOST_GRACE = 0.25
SWIPE_WINDOW = 0.45
SWIPE_DISTANCE = 0.11
SLIDE_COOLDOWN = 0.70
SETTLE_TIME = 0.20
SETTLE_DISTANCE = 0.04
CLEAR_COOLDOWN = 0.50
TOOLBAR_ZONE = 90
JUMP_LIMIT = 0.20
CANVAS_SMOOTHING = 0.7
FILTER_MIN_CUTOFF = 1.0
FILTER_BETA = 0.02
DRAW_LOCKOUT = 0.6
ARROW_KEYS = {
    65363: 2555904,
    65361: 2424832,
    16777236: 2555904,
    16777234: 2424832,
}
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def _find_model(path):
    if not os.path.isabs(path):
        path = os.path.join(BASE_DIR, path)
    for candidate in (path, os.path.join(BASE_DIR, "hand_landmarker.task")):
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    print(f"[vision] Model missing, downloading to {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, path + ".part")
        os.replace(path + ".part", path)
    except OSError as error:
        if os.path.exists(path + ".part"):
            os.remove(path + ".part")
        raise FileNotFoundError(
            f"Put hand_landmarker.task at {path} (download failed: {error})"
        ) from error
    return path


def _reach(points, tip, pip):
    return dist(points[tip], points[0]) / max(dist(points[pip], points[0]), 1)


def _read_pose(points, drawing):
    index = _reach(points, 8, 6)
    others = [_reach(points, tip, tip - 2) for tip in (12, 16, 20)]
    if drawing and index > 1.05 and max(others[:2]) < 1.15:
        return "DRAW"
    if index > 1.18 and max(others) < 1.08:
        return "DRAW"
    pose = classify(points)
    if pose == "IDLE":
        return "FIST" if max(index, *others) < 1.0 else "HOVER"
    if pose == "CLEAR" and min(index, *others) < 1.2:
        return "HOVER"
    return pose


def _patch_canvas():
    try:
        import canvas
    except ImportError:
        return
    canvas.SMOOTHING = CANVAS_SMOOTHING
    original = canvas.DrawingCanvas.update
    if getattr(original, "handles_clear", False):
        return

    def update(self, state, frame):
        if state.get("gesture") == "CLEAR":
            self.clear()
        return original(self, state, frame)

    update.handles_clear = True
    canvas.DrawingCanvas.update = update


def _patch_arrow_keys():
    original = cv2.waitKeyEx
    if getattr(original, "maps_arrows", False):
        return

    def wait_key(delay=0):
        key = original(delay)
        return ARROW_KEYS.get(key, key)

    wait_key.maps_arrows = True
    cv2.waitKeyEx = wait_key


class HandTracker:
    def __init__(self, model_path=DEFAULT_MODEL):
        model_path = _find_model(model_path)
        compvision.MIN_CUTOFF = FILTER_MIN_CUTOFF
        compvision.BETA = FILTER_BETA
        self.stream = LandmarkStream(model_path, FACE_MODEL)
        _patch_canvas()
        _patch_arrow_keys()
        self.smoother = LandmarkSmoother()
        self.seen = 0
        self.last_seen = 0.0
        self.last_slide = 0.0
        self.last_clear = 0.0
        self.last_draw = 0.0
        self._reset()
        atexit.register(self.close)

    @property
    def fps(self):
        return self.stream.fps if self.stream is not None else 0.0

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def _reset(self):
        self.smoother.reset()
        self.stable = self.candidate = "NONE"
        self.count = 0
        self.points = None
        self.cursor = None
        self.pulse = None
        self.streak = 0
        self.history = deque()
        self.swipe_armed = True

    def process(self, frame):
        height, width = frame.shape[:2]
        if self.stream is not None:
            self.stream.submit(frame)       # submit() resizes into its own array, no copy needed
            seq, hand, _ = self.stream.latest()
        else:
            seq, hand = self.seen, None

        now = time.monotonic()              # one clock for everything (callback times arrive in bursts)
        if seq != self.seen:
            self.seen = seq
            if hand is not None and self._looks_like_hand(hand, width, height):
                self.streak += 1
                # a hand that is already being tracked is accepted at once; a NEW one must show up
                # in a few results in a row, so a one-frame false detection (shirt, face) is ignored
                if self.points is not None or self.streak >= ACQUIRE_RESULTS:
                    self._update(hand, width, height, now)
            else:
                self.streak = 0

        if self.points is not None and now - self.last_seen > LOST_GRACE:
            self._reset()

        if self.points is not None:
            for a, b in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    self.points[a],
                    self.points[b],
                    (255, 255, 255),
                    3,
                    cv2.LINE_AA,
                )
            for point in self.points:
                cv2.circle(frame, point, 7, (0, 255, 0), -1, cv2.LINE_AA)

        return self._state()

    @staticmethod
    def _looks_like_hand(hand, width, height):
        """Cheap sanity check on the 21 landmarks: the model sometimes 'finds' a hand in a shirt,
        a face or a curtain, and those skeletons have impossible proportions or size."""
        pts = hand * (width, height)
        if not np.isfinite(pts).all():
            return False
        if (hand < -0.25).any() or (hand > 1.25).any():
            return False
        palm = math.dist(pts[0], pts[9])                     # wrist -> middle knuckle
        if not (MIN_PALM * height < palm < MAX_PALM * height):
            return False
        if not (0.25 < math.dist(pts[5], pts[17]) / palm < 1.9):   # knuckle row vs palm length
            return False
        reach = max(math.dist(pts[0], pts[tip]) for tip in (4, 8, 12, 16, 20))
        if reach >= 3.0 * palm:                              # fingers cannot be far longer than the palm
            return False
        # bone lengths do not change when a finger curls, so each finger's 3 segments added up
        # must stay a sensible multiple of the palm (random / fake skeletons break this)
        for base in (5, 9, 13, 17):
            chain = sum(math.dist(pts[base + i], pts[base + i + 1]) for i in range(3))
            if not (0.2 * palm < chain < 1.9 * palm):
                return False
        return True

    def _update(self, hand, width, height, now):
        previous = self.cursor
        smooth = self.smoother(hand * (width, height), now)
        points = [
            (
                min(max(int(round(x)), 0), width - 1),
                min(max(int(round(y)), 0), height - 1),
            )
            for x, y in smooth
        ]
        self.points = points
        self.last_seen = now

        raw = _read_pose(points, self.stable == "DRAW")
        entered = self._stabilize(raw)
        self._move_cursor(raw, points)
        if self.stable == "DRAW":
            self.last_draw = now
        if entered and DEBUG_POSE:
            print(f"[vision] {self.stable}")

        if (
            self.stable == "DRAW"
            and previous is not None
            and self.cursor is not None
            and math.dist(previous, self.cursor) > JUMP_LIMIT * width
        ):
            self.stable = "HOVER"
            self.candidate, self.count = "HOVER", 0

        if entered and self.stable in ("NEXT", "PREV"):
            self._slide(1 if self.stable == "NEXT" else -1, now)
        elif entered and self.stable == "CLEAR":
            if now - self.last_clear >= CLEAR_COOLDOWN:
                self.pulse = "CLEAR"
                self.last_clear = now

        self._track_swipe(hand, width, height, now)

    def _stabilize(self, raw):
        if raw != self.candidate:
            self.candidate, self.count = raw, 0
        self.count += 1

        if self.stable == "DRAW":
            needed = 6 if raw in ("CLEAR", "FIST", "NEXT", "PREV") else 4
        elif raw in ("DRAW", "HOVER"):
            needed = 2
        elif raw == "FIST":
            needed = 8
        elif raw in ("NEXT", "PREV"):
            needed = 6
        else:
            needed = 4

        if self.count >= needed and raw != self.stable:
            self.stable = raw
            return True
        return False

    def _move_cursor(self, raw, points):
        if self.stable == "DRAW" and raw != "DRAW" and self.cursor:
            return
        if self.stable in ("ERASE", "CLEAR"):
            self.cursor = tuple(
                sum(points[i][k] for i in (8, 12, 16)) // 3 for k in (0, 1)
            )
        else:
            self.cursor = points[8]

    def _slide(self, direction, now):
        if (
            now - self.last_slide < SLIDE_COOLDOWN
            or now - self.last_draw < DRAW_LOCKOUT
        ):
            if DEBUG_SWIPE:
                print(
                    f"[swipe-debug] blocked: "
                    f"since_last_slide={now - self.last_slide:.2f}s "
                    f"since_draw={now - self.last_draw:.2f}s"
                )
            return
        if REVERSE_SLIDES:
            direction = -direction
        self.pulse = "SWIPE_RIGHT" if direction > 0 else "SWIPE_LEFT"
        self.last_slide = now

    def _track_swipe(self, hand, width, height, now):
        if (
            self.stable != "HOVER"
            or self.points is None
            or self.points[8][1] < TOOLBAR_ZONE
        ):
            self.history.clear()
            if now - self.last_slide >= SLIDE_COOLDOWN:
                self.swipe_armed = True
            return

        x = float(hand[9][0]) * width
        y = float(hand[9][1]) * height
        self.history.append((now, x, y))
        while now - self.history[0][0] > SWIPE_WINDOW:
            self.history.popleft()

        if not self.swipe_armed:
            recent = [px for t, px, _ in self.history if now - t <= SETTLE_TIME]
            still = (
                bool(recent)
                and max(recent) - min(recent) < SETTLE_DISTANCE * width
            )
            if (
                now - self.last_slide >= SLIDE_COOLDOWN
                and len(recent) >= 3
                and still
            ):
                self.swipe_armed = True
                self.history.clear()
            return

        dx = x - self.history[0][1]
        dy = y - self.history[0][2]
        if DEBUG_SWIPE and abs(dx) > 0.12 * width:
            print(
                f"[swipe-debug] moved dx={dx / width:+.2f} dy={dy / height:+.2f} "
                f"(need {SWIPE_DISTANCE:.2f} wide)"
            )
        if abs(dx) > SWIPE_DISTANCE * width and abs(dx) > 2 * abs(dy):
            self._slide(1 if dx > 0 else -1, now)
            self.swipe_armed = False
            self.history.clear()

    def _state(self):
        detected = self.points is not None
        pulse, self.pulse = self.pulse, None

        gesture = self.stable if detected else "NONE"
        if gesture == "CLEAR":
            gesture = "ERASE"
        elif gesture in ("NEXT", "PREV"):
            gesture = "NONE"
        if pulse:
            gesture = pulse

        pinch = (
            math.dist(self.points[4], self.points[8])
            if detected and self.points is not None
            else 0.0
        )

        return {
            "hand_detected": detected,
            "cursor": self.cursor,
            "gesture": gesture,
            "mode": gesture if gesture in ("CLEAR", "ERASE") else "HAND",
            "landmarks": self.points,
            "drawing": gesture == "DRAW",
            "erasing": gesture == "ERASE",
            "pinch_distance": pinch,
        }
