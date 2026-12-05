"""
make_demo_slides.py  -  creates the 5-slide demo deck about this project in slides/.

    python make_demo_slides.py

You can also replace these with your own slides: in PowerPoint use
File > Export > PNG, and put the images in slides/ (slide_1.png, slide_2.png, ...).
"""

import os
import cv2
import numpy as np

W, H = 1280, 720
BG, ACCENT, TEXT, MUTED = (40, 26, 18), (255, 200, 0), (245, 245, 245), (190, 180, 170)
FONT = cv2.FONT_HERSHEY_DUPLEX

SLIDES = [
    ("Touchless Air-Canvas", "Present and annotate slides with only your hand", [
        "A webcam tracks 21 points on your hand",
        "Draw, point with a laser, erase and change slides",
        "No mouse, no keyboard, no clicker",
    ]),
    ("How It Works", "Three modules, one shared state", [
        "vision.py   - hand tracking + gestures (MediaPipe)",
        "canvas.py   - drawing layer, toolbar, laser",
        "actions.py  - slides, keyboard, PDF export",
        "main.py     - connects everything every frame",
    ]),
    ("The Five Gestures", "One hand, five commands", [
        "Index finger up        ->  draw",
        "Index + middle up      ->  hover / pick tools",
        "Open palm              ->  erase",
        "Swipe left / right     ->  change slide",
        "Fist held for 1 second ->  save to PDF",
    ]),
    ("Presentation Features", "Beyond basic drawing", [
        "Fading neon laser pointer",
        "Annotate directly on top of your slides",
        "One-gesture PDF notes export",
        "Shapes snap clean when you hold still",
    ]),
    ("Try It Yourself", "Thank you!", [
        "Draw a circle here and hold still...",
        "Then make a fist to save these notes",
        "Questions?",
    ]),
]


def make_slide(i, title, subtitle, bullets):
    img = np.full((H, W, 3), BG, np.uint8)
    cv2.rectangle(img, (0, 0), (W, 10), ACCENT, -1)
    cv2.putText(img, title, (80, 150), FONT, 2.0, TEXT, 3, cv2.LINE_AA)
    cv2.putText(img, subtitle, (82, 205), FONT, 0.95, ACCENT, 1, cv2.LINE_AA)
    cv2.line(img, (80, 240), (W - 80, 240), (90, 70, 60), 2)
    for j, b in enumerate(bullets):
        y = 310 + j * 62
        cv2.circle(img, (95, y - 10), 7, ACCENT, -1, cv2.LINE_AA)
        cv2.putText(img, b, (125, y), FONT, 0.95, MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, f"{i} / {len(SLIDES)}", (W - 150, H - 30), FONT, 0.7, (120, 110, 100), 1, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    os.makedirs("slides", exist_ok=True)
    for i, (t, s, b) in enumerate(SLIDES, 1):
        path = os.path.join("slides", f"slide_{i}.png")
        cv2.imwrite(path, make_slide(i, t, s, b))
        print("wrote", path)
