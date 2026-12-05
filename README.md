# Touchless Air-Canvas & Gesture Presentation Controller

Present and annotate slides using only hand gestures in front of a webcam.

## Setup

```
python -m venv venv
venv\Scripts\activate            (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python make_demo_slides.py        (creates the 5 demo slides in slides/)
python main.py
```

Download `hand_landmarker.task` from Google MediaPipe into `models/`.

No hand tracking yet? `python main.py --mouse` runs the whole app with the mouse.

## Architecture

```
 webcam ──► vision.py ──state──► actions.py ──► slides / OS arrow keys / PDF
 (main.py)  HandTracker     │     ActionManager
                            ▼
                        canvas.py ──► finished frame ──► window (main.py)
                        DrawingCanvas
```

Every frame, `main.py`:
1. reads the webcam and mirrors it
2. `state = tracker.process(frame)`
3. `events = actions.update(state)` → next/prev slide, save, shape snap
4. picks the background (current slide with a small webcam view, or the webcam)
5. `frame = canvas.update(state, background)`
6. draws the status bar and shows the window

Shared state (from Person 1, every frame):
```python
state = {"hand_detected": True, "cursor": (640, 360),
         "gesture": "DRAW",   # DRAW | HOVER | ERASE | SWIPE_LEFT | SWIPE_RIGHT | FIST
         "pinch_distance": 45.0}
```

### What main.py expects from teammates
- **vision.py**: `HandTracker(model_path=...)` (or `HandTracker()`) with `.process(frame) -> state`.
  The frame passed in is already mirrored and 1280×720.
- **canvas.py**: `DrawingCanvas(width, height)` (or `DrawingCanvas()`) with `.update(state, frame) -> frame`.
  Optional extras main.py uses if they exist:
  - `canvas.layer`: 720×1280×3 uint8 drawing layer, black = empty. Needed for per-slide notes, clean PDF pages and shape snapping.
  - `canvas.color`, `canvas.thickness`: current brush (used for snapped shapes).
  - `canvas.clear()`.
  - `canvas.save_requested = True` / `canvas.clear_requested = True`: set these when the toolbar Save / Clear button is hovered; main.py does the action and resets them.

## Gesture guide

| Gesture | Action |
|---|---|
| Index finger up | Draw |
| Index + middle up | Hover / select toolbar buttons |
| Open palm | Erase |
| Swipe left / right | Previous / next slide |
| Fist held 1 s | Save the annotated slide into the PDF |
| Hold still 0.8 s after drawing | Snap the rough circle / rectangle / triangle / line into a clean shape |

Keyboard backups: `N`/`P` or arrow keys slides, `S` save, `C` clear, `K` send arrow keys to PowerPoint, `R` reload slides, `Q` quit.

To control real PowerPoint: start the slideshow, press `K` in our window, then click on PowerPoint so it has focus. Swipes will now press Left/Right there.

Saved notes go to `exports/notes_<date-time>.pdf` (pages also kept as PNGs in `exports/session_<date-time>/`).

## Files

| File | Owner | Contents |
|---|---|---|
| `main.py` | Person 3 | Webcam loop, joins all modules |
| `vision.py` | Person 1 | Hand tracking, gestures, smoothing |
| `canvas.py` | Person 2 | Drawing layer, toolbar, laser, brush |
| `actions.py` | Person 3 | `SlideDeck`, `KeyController`, `PDFExporter`, `ShapeSnapper`, `ActionManager` |
| `dev_fallbacks.py` | Person 3 | Mouse tracker + simple canvas for testing before the real modules are ready |
| `make_demo_slides.py` | Person 3 | Generates the 5-slide demo deck |

## Contributions
- **Person 1**: vision.py – hand tracking, finger-up detection, smoothing, swipe cooldown.
- **Person 2**: canvas.py – drawing layer, toolbar, neon laser, speed-sensitive brush, badges.
- **Person 3**: main.py integration, actions.py (slide loader, OS keyboard control, PDF notes export, auto-shape snapping), demo deck, repo management.
