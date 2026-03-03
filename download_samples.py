"""
Generate a synthetic car image and a car video for the preprocessing
assignment.  Fully offline — no network downloads required.
Run once before preprocessing.py.
"""

import cv2
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

IMAGE_PATH = DATA_DIR / "car.jpg"
VIDEO_PATH = DATA_DIR / "car_video.mp4"

TARGET_W, TARGET_H = 640, 480
FPS = 25
DURATION_SEC = 6


# ──────────────────────────────────────────────
#  Drawing helpers
# ──────────────────────────────────────────────

def _draw_scene(car_x: int, bg_shift: int) -> np.ndarray:
    """
    Render one frame: sky + road + background buildings + car.
    car_x   – horizontal centre of the car body
    bg_shift – pixel offset for scrolling background (parallax)
    """
    W, H = TARGET_W, TARGET_H
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    # ── Sky gradient ──────────────────────────────────────────────────────
    for row in range(H):
        t = row / H
        b = int(135 * (1 - t) + 60 * t)
        g = int(206 * (1 - t) + 80 * t)
        r = int(235 * (1 - t) + 60 * t)
        canvas[row, :] = (b, g, r)

    road_y = int(H * 0.62)

    # ── Background buildings (scrolling) ─────────────────────────────────
    bld_colors = [(100, 90, 80), (80, 100, 90), (90, 80, 110)]
    bld_specs = [  # (x_orig, width, height)
        (30, 60, 120), (120, 80, 100), (230, 50, 140),
        (310, 90, 110), (430, 70, 130), (530, 55, 95),
        (620, 80, 115), (700, 60, 100),
    ]
    for i, (bx, bw, bh) in enumerate(bld_specs):
        sx = (bx - bg_shift // 2) % (W + 100) - 50
        by = road_y - bh
        color = bld_colors[i % len(bld_colors)]
        cv2.rectangle(canvas, (sx, by), (sx + bw, road_y), color, -1)
        # Windows
        for wy in range(by + 10, road_y - 15, 20):
            for wxx in range(sx + 8, sx + bw - 8, 18):
                cv2.rectangle(canvas, (wxx, wy), (wxx + 10, wy + 12),
                              (200, 230, 255), -1)

    # ── Road ─────────────────────────────────────────────────────────────
    cv2.rectangle(canvas, (0, road_y), (W, H), (55, 55, 55), -1)
    # Kerb line
    cv2.line(canvas, (0, road_y), (W, road_y), (180, 180, 180), 3)
    # Dashed centre line (scrolling)
    dash_len, gap = 50, 30
    step = dash_len + gap
    start_x = -(bg_shift % step)
    y_mid = road_y + (H - road_y) // 2
    for dx in range(start_x, W + step, step):
        cv2.line(canvas, (dx, y_mid), (dx + dash_len, y_mid), (240, 240, 100), 3)

    # ── Car body (side view) ─────────────────────────────────────────────
    body_w, body_h = 300, 75
    roof_w, roof_h = 165, 50
    body_y = road_y - body_h
    roof_y = body_y - roof_h
    cx = car_x

    # Shadow
    shadow_pts = np.array([
        [cx - body_w // 2 + 20, road_y],
        [cx + body_w // 2 - 20, road_y],
        [cx + body_w // 2 - 10, road_y + 8],
        [cx - body_w // 2 + 10, road_y + 8],
    ], np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [shadow_pts], (30, 30, 30))
    cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0, canvas)

    # Body trapezoid
    body_pts = np.array([
        [cx - body_w // 2,       body_y + body_h],
        [cx - body_w // 2 + 25,  body_y],
        [cx + body_w // 2 - 25,  body_y],
        [cx + body_w // 2,       body_y + body_h],
    ], np.int32)
    cv2.fillPoly(canvas, [body_pts], (30, 80, 180))   # blue car
    cv2.polylines(canvas, [body_pts], True, (20, 50, 120), 2)

    # Roof
    roof_pts = np.array([
        [cx - roof_w // 2 - 18, body_y + 4],
        [cx - roof_w // 2,      roof_y],
        [cx + roof_w // 2,      roof_y],
        [cx + roof_w // 2 + 18, body_y + 4],
    ], np.int32)
    cv2.fillPoly(canvas, [roof_pts], (20, 60, 140))
    cv2.polylines(canvas, [roof_pts], True, (10, 40, 100), 2)

    # Left window
    lw = np.array([
        [cx - roof_w // 2 - 10, body_y + 4],
        [cx - roof_w // 2,      roof_y + 6],
        [cx - 12,               roof_y + 6],
        [cx - 12,               body_y + 4],
    ], np.int32)
    cv2.fillPoly(canvas, [lw], (200, 230, 255))
    cv2.polylines(canvas, [lw], True, (10, 40, 100), 1)

    # Right window
    rw = np.array([
        [cx + 12,               body_y + 4],
        [cx + 12,               roof_y + 6],
        [cx + roof_w // 2,      roof_y + 6],
        [cx + roof_w // 2 + 10, body_y + 4],
    ], np.int32)
    cv2.fillPoly(canvas, [rw], (200, 230, 255))
    cv2.polylines(canvas, [rw], True, (10, 40, 100), 1)

    # Bonnet highlight
    cv2.line(canvas,
             (cx + body_w // 2 - 80, body_y + 10),
             (cx + body_w // 2 - 35, body_y + 10),
             (80, 130, 220), 3)

    # Wheels
    wheel_y = road_y
    wheel_r = 36
    for wx in [cx - body_w // 2 + 60, cx + body_w // 2 - 60]:
        cv2.circle(canvas, (wx, wheel_y), wheel_r, (25, 25, 25), -1)
        cv2.circle(canvas, (wx, wheel_y), wheel_r - 10, (90, 90, 90), -1)
        cv2.circle(canvas, (wx, wheel_y), 10, (200, 200, 200), -1)
        for angle in range(0, 360, 60):
            rad = np.deg2rad(angle)
            spx = int(wx + (wheel_r - 15) * np.cos(rad))
            spy = int(wheel_y + (wheel_r - 15) * np.sin(rad))
            cv2.line(canvas, (wx, wheel_y), (spx, spy), (150, 150, 150), 2)

    # Headlight
    cv2.ellipse(canvas,
                (cx + body_w // 2 - 18, body_y + 28),
                (14, 10), 0, 0, 360, (0, 220, 255), -1)
    # Tail-light
    cv2.ellipse(canvas,
                (cx - body_w // 2 + 18, body_y + 28),
                (12, 9), 0, 0, 360, (0, 0, 220), -1)

    return canvas


# ──────────────────────────────────────────────
#  Public API
# ──────────────────────────────────────────────

def create_image():
    if IMAGE_PATH.exists():
        print(f"[skip] {IMAGE_PATH} already exists.")
        return
    print(f"Generating synthetic car image → {IMAGE_PATH} …")
    frame = _draw_scene(car_x=TARGET_W // 2, bg_shift=0)
    cv2.imwrite(str(IMAGE_PATH), frame)
    print("  Done.")


def create_video():
    if VIDEO_PATH.exists():
        print(f"[skip] {VIDEO_PATH} already exists.")
        return
    total_frames = FPS * DURATION_SEC
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(VIDEO_PATH), fourcc, FPS,
                             (TARGET_W, TARGET_H))
    print(f"Generating synthetic car video ({DURATION_SEC}s @ {FPS}fps)"
          f" → {VIDEO_PATH} …")

    for i in range(total_frames):
        t = i / total_frames                          # 0 → 1
        # Car drives right-to-left across the frame
        car_x = int(TARGET_W * 1.2 - TARGET_W * 1.4 * t)
        bg_shift = int(i * 4)                         # background parallax
        frame = _draw_scene(car_x=car_x, bg_shift=bg_shift)
        writer.write(frame)

    writer.release()
    print("  Done.")


if __name__ == "__main__":
    create_image()
    create_video()
    print("\nSample data ready.  Now run:  python preprocessing.py")
