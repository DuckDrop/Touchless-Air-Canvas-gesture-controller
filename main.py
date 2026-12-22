"""
main.py  -  Entry point. Runs the webcam loop and connects the 3 modules.

    vision.py   (Person 1)  HandTracker().process(frame)       -> state dict
    canvas.py   (Person 2)  DrawingCanvas().update(state, frame) -> finished frame
    actions.py  (Person 3)  slides, keyboard, PDF export, shape snapping

If vision.py or canvas.py isn't finished yet, main.py automatically uses the
stand-ins in dev_fallbacks.py (mouse instead of hand, basic canvas), so the
whole app can be tested at any time.

Run:
    python main.py                 # real modules if available
    python main.py --mouse         # force mouse control (no hand tracking)
    python main.py --slides my_deck --camera 1

Keys (always work, handy during the demo):
    N / P   next / previous slide          S   save slide to PDF
    C       clear drawing                  K   toggle sending arrow keys to the OS
    O       desktop mode on/off (also Ctrl+Alt+D from anywhere)
    R       reload the slides folder       Q / Esc   quit
    B       fullscreen on/off (or start with --fullscreen)
    V       webcam full-screen view on/off (slide hidden; or start with --camera-only)
    W       drawing mode                   L         slides mode      M / Tab   switch mode
  Mouse mode only:  left-drag draw, right-drag erase, A / D swipe, F fist
"""

import argparse
import os
import threading
import time

import cv2
import numpy as np

from actions import SlideDeck, KeyController, PDFExporter, ShapeSnapper, ActionManager
import desktop

from app_support import (WIDTH, HEIGHT, WINDOW, MODEL_PATH, load_tracker, load_canvas, open_camera,
                         get_layer, clear_canvas, compose_clean, picture_in_picture, draw_hud)


# --------------------------------------------------------------------------- #
#  Main loop
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Touchless Air-Canvas & Gesture Presentation Controller")
    ap.add_argument("--mouse", action="store_true", help="control with the mouse instead of your hand")
    ap.add_argument("--slides", default="slides", help="folder of slide images (default: slides)")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    ap.add_argument("--os-keys", action="store_true", help="start with arrow-key forwarding ON")
    ap.add_argument("--fullscreen", action="store_true", help="start in fullscreen (B toggles)")
    ap.add_argument("--camera-only", action="store_true",
                    help="show the webcam full-frame instead of the slide (V toggles)")
    args = ap.parse_args()

    desktop.enable_dpi_awareness()      # real pixel coordinates for the desktop overlay

    # Resizable window, opened smaller than the 1280x720 frame so it fits on screens
    # with Windows display scaling (125%/150%). Drag the corners to resize.
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 540)
    full = args.fullscreen
    cam_view = args.camera_only         # True = webcam fills the frame, slide hidden
    if full:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cap = open_camera(args.camera)
    tracker, mouse_mode = load_tracker(args.mouse)
    canvas = load_canvas()

    deck = SlideDeck(args.slides, (WIDTH, HEIGHT))
    print(f"[main] {deck.label()} loaded from '{args.slides}/'")
    keys = KeyController(enabled=args.os_keys)
    exporter = PDFExporter("exports")
    snapper = ShapeSnapper()
    actions = ActionManager()

    slide_layers = {}                 # slide index -> saved drawing, so notes stay on each slide
    message, flash_until = None, 0.0
    fps, last_t = 0.0, time.time()
    blank = np.full((HEIGHT, WIDTH, 3), 40, np.uint8)

    def say(text, seconds=2.5):
        nonlocal message
        message = (text, time.time() + seconds)
        print("[main]", text)

    def change_slide(step):
        layer = get_layer(canvas)
        old = deck.index
        moved = deck.next() if step > 0 else deck.prev()
        keys.press("right" if step > 0 else "left")
        if moved:
            if layer is not None:
                slide_layers[old] = layer.copy()
                layer[:] = slide_layers.get(deck.index, 0)
            else:
                clear_canvas(canvas)
            say(deck.label())
        elif deck.has_slides:
            say("Last slide" if step > 0 else "First slide")

    def save(background):
        nonlocal flash_until
        layer = get_layer(canvas)
        image = compose_clean(background, layer) if layer is not None else last_output
        slide_no = deck.index + 1 if deck.has_slides else None
        png, pdf = exporter.save_slide(image, slide_no)
        flash_until = time.time() + 0.4
        say(f"Saved -> {pdf or png}", 4)

    # ---- Desktop mode: draw on top of the whole screen (O key or Ctrl+Alt+D) ----
    session = None
    toggle_event = threading.Event()
    hotkeys = desktop.Hotkeys(toggle_event.set)

    def toggle_desktop():
        nonlocal session
        if session is None:
            try:
                session = desktop.DesktopSession(frame_size=(WIDTH, HEIGHT))
            except Exception as e:
                say(f"Desktop mode unavailable: {e}", 5)
                return
        session.toggle()
        say("Desktop mode ON" if session.active else "Desktop mode off", 3)

    last_output = blank.copy()

    while True:
        # 1. camera frame (mirrored, so moving right moves the cursor right)
        cam = None
        if cap is not None:
            ok, cam = cap.read()
            if ok:
                cam = cv2.flip(cv2.resize(cam, (WIDTH, HEIGHT)), 1)
            else:
                cam = None
        if cam is None:
            cam = blank.copy()

        # 2. vision
        state = tracker.process(cam)
        state.setdefault("hand_detected", False)
        state["fps"] = fps

        if toggle_event.is_set():
            toggle_event.clear()
            toggle_desktop()

        if session is not None and session.active:
            # DESKTOP MODE: the overlay does all the drawing; this window just shows the camera
            session.process(state)
            output = cam
            cv2.rectangle(output, (0, HEIGHT - 34), (WIDTH, HEIGHT), (0, 0, 0), -1)
            cv2.putText(output, f"DESKTOP MODE   |   in front: {session.focus or '?'}   |   O or Ctrl+Alt+D to exit",
                        (12, HEIGHT - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            last_output = output
            cv2.imshow(WINDOW, output)
        else:
            # 3. actions from gestures + toolbar buttons
            events = actions.update(state)
            if hasattr(canvas, "filter_events"):          # drawing mode ignores swipes, slides mode ignores snap
                events = canvas.filter_events(events)
            if getattr(canvas, "save_requested", False):
                canvas.save_requested = False
                events.append("SAVE")
            if getattr(canvas, "clear_requested", False):
                canvas.clear_requested = False
                clear_canvas(canvas)

            for ev in events:
                if ev == "NEXT_SLIDE":
                    change_slide(+1)
                elif ev == "PREV_SLIDE":
                    change_slide(-1)

            step = getattr(canvas, "slide_request", 0)    # toolbar PREV / NEXT buttons (slides mode)
            if step:
                canvas.slide_request = 0
                change_slide(step)
            notice = getattr(canvas, "notice", None)      # e.g. "SLIDES mode - ..."
            if notice:
                canvas.notice = None
                say(notice)

            # 4. background: slide (with small webcam view) or the webcam itself
            slide = deck.current()
            if slide is None or cam_view:
                background = cam
            else:
                background = picture_in_picture(slide, cam)

            # 5. shape snapping, before the canvas draws this frame
            if "SNAP" in events and get_layer(canvas) is not None:
                stroke = actions.take_stroke()
                shape = snapper.classify(stroke)
                if shape:
                    layer = get_layer(canvas)
                    color = tuple(int(c) for c in getattr(canvas, "color", (0, 0, 255)))
                    thick = int(getattr(canvas, "thickness", 6))
                    snapper.erase_stroke(layer, stroke, thick)
                    snapper.draw(layer, shape, color, thick)
                    say(f"Snapped to {shape['type']}")

            # 6. canvas draws strokes, toolbar, cursor
            output = canvas.update(state, background)
            if output is None:
                output = background
            last_output = output

            if "SAVE" in events:
                save(slide if (slide is not None and not cam_view) else cam)

            # 7. HUD + show
            draw_hud(output, deck, keys, actions, state, message, flash_until, mouse_mode)
            cv2.imshow(WINDOW, output)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_t, 1e-6))
        last_t = now

        # 8. keyboard shortcuts
        key = cv2.waitKeyEx(1)
        if key != -1:
            k = key & 0xFF
            if mouse_mode and tracker.handle_key(k):
                pass
            elif hasattr(canvas, "handle_key") and canvas.handle_key(k):
                pass
            elif k in (ord("q"), ord("Q"), 27):
                break
            # While OS arrow keys are ON, our own injected arrow presses can come back to this
            # window; ignore arrow keys then, otherwise each swipe re-triggers itself in a loop.
            elif k in (ord("n"), ord("N")) or (key == 2555904 and not keys.enabled):  # N or Right arrow
                change_slide(+1)
            elif k in (ord("p"), ord("P")) or (key == 2424832 and not keys.enabled):  # P or Left arrow
                change_slide(-1)
            elif k in (ord("s"), ord("S")):
                save(slide if (slide is not None and not cam_view) else cam)
            elif k in (ord("c"), ord("C")):
                clear_canvas(canvas)
                say("Cleared")
            elif k in (ord("o"), ord("O")):
                toggle_desktop()
            elif k in (ord("k"), ord("K")):
                say("OS arrow keys " + ("ON" if keys.toggle() else "off"))
            elif k in (ord("b"), ord("B")):                 # B = big / fullscreen toggle
                full = not full
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
                if not full:                                # leaving fullscreen: restore the small size
                    cv2.resizeWindow(WINDOW, 960, 540)
            elif k in (ord("v"), ord("V")):                 # V = webcam full-frame view
                cam_view = not cam_view
                say("Webcam view" if cam_view else "Slide view")
            elif k in (ord("r"), ord("R")):
                deck.reload()
                say(f"Reloaded: {deck.label()}")

        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    if session is not None:
        session.close()
    hotkeys.stop()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    if exporter.saved:
        print(f"[main] Notes saved in {exporter.pdf_path if os.path.exists(exporter.pdf_path) else exporter.session_dir}")


if __name__ == "__main__":
    main()
