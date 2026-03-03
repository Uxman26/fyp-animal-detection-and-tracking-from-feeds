"""
preprocessing.py – Image & Video Preprocessing Pipeline
Assignment: Prototype Phase – "Animal Detection and Tracking from Video Feeds"

Usage
-----
  python preprocessing.py                  # run both parts with default paths
  python preprocessing.py --part a         # image only
  python preprocessing.py --part b         # video only
  python preprocessing.py --no-display     # skip GUI windows (headless / CI)
"""

import argparse
import cv2
import numpy as np
from pathlib import Path

# ── Tunable constants ──────────────────────────────────────────────────────────
RESIZE_WIDTH  = 640
RESIZE_HEIGHT = 480
GAUSSIAN_KERNEL = (5, 5)   # must be odd × odd
CANNY_LOW  = 50
CANNY_HIGH = 150


# ── Core processing functions ─────────────────────────────────────────────────

def resize_image(img: np.ndarray) -> np.ndarray:
    """Resize to the standard 640×480 resolution."""
    return cv2.resize(img, (RESIZE_WIDTH, RESIZE_HEIGHT))


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to single-channel grayscale."""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def reduce_noise(img: np.ndarray) -> np.ndarray:
    """Apply Gaussian blur to smooth out high-frequency noise."""
    return cv2.GaussianBlur(img, GAUSSIAN_KERNEL, sigmaX=0)


def detect_edges(img: np.ndarray) -> np.ndarray:
    """Run Canny edge detector on a grayscale / noise-reduced image."""
    return cv2.Canny(img, CANNY_LOW, CANNY_HIGH)


# ── Part A: single image ───────────────────────────────────────────────────────

def process_image(input_path: Path, output_dir: Path, show: bool = True) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(input_path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {input_path}")

    # Pipeline
    img      = resize_image(img)
    gray     = to_grayscale(img)
    denoised = reduce_noise(gray)
    edges    = detect_edges(denoised)

    # Save individual stages
    cv2.imwrite(str(output_dir / "01_original.png"),      img)
    cv2.imwrite(str(output_dir / "02_grayscale.png"),     gray)
    cv2.imwrite(str(output_dir / "03_noise_reduced.png"), denoised)
    cv2.imwrite(str(output_dir / "04_edges.png"),         edges)

    # Save 2×2 montage for easy comparison
    top    = np.hstack([img, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)])
    bottom = np.hstack([cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR),
                        cv2.cvtColor(edges,    cv2.COLOR_GRAY2BGR)])
    montage = np.vstack([top, bottom])

    # Label each quadrant
    labels = ["Original", "Grayscale", "Noise Reduced", "Edges (Canny)"]
    positions = [(10, 30), (RESIZE_WIDTH + 10, 30),
                 (10, RESIZE_HEIGHT + 30), (RESIZE_WIDTH + 10, RESIZE_HEIGHT + 30)]
    for label, pos in zip(labels, positions):
        cv2.putText(montage, label, pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(str(output_dir / "00_montage.png"), montage)

    print(f"[Part A] Saved 5 images to {output_dir}/")

    if show:
        cv2.imshow("Original",      img)
        cv2.imshow("Grayscale",     gray)
        cv2.imshow("Noise Reduced", denoised)
        cv2.imshow("Edges (Canny)", edges)
        print("  Press any key in an image window to close …")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ── Part B: video ──────────────────────────────────────────────────────────────

def process_video(input_path:      Path,
                  output_path:     Path,
                  output_frames_dir: Path,
                  show: bool = True) -> None:

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot load video: {input_path}")

    fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # Processed video is grayscale → store as 1-ch (isColor=False)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps,
                             (RESIZE_WIDTH, RESIZE_HEIGHT), isColor=False)

    frame_idx   = 0
    saved_frames = 0

    print(f"[Part B] Processing video …  (press q in a window to stop early)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Pipeline per frame
        frame    = resize_image(frame)
        gray     = to_grayscale(frame)
        denoised = reduce_noise(gray)
        edges    = detect_edges(denoised)

        writer.write(edges)

        # Save a sample frame every 30 frames (≈ every second at 25 fps)
        if frame_idx % 30 == 0:
            stem = f"frame_{frame_idx:05d}"
            cv2.imwrite(str(output_frames_dir / f"{stem}_original.png"),  frame)
            cv2.imwrite(str(output_frames_dir / f"{stem}_gray.png"),      gray)
            cv2.imwrite(str(output_frames_dir / f"{stem}_denoised.png"),  denoised)
            cv2.imwrite(str(output_frames_dir / f"{stem}_edges.png"),     edges)
            saved_frames += 1

        if show:
            cv2.imshow("Original Frame", frame)
            cv2.imshow("Processed (Edges)", edges)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    print(f"[Part B] Processed {frame_idx} frames.")
    print(f"         Saved edge-detected video → {output_path}")
    print(f"         Saved {saved_frames} sample frame sets → {output_frames_dir}/")


# ── CLI entry point ────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Image & Video Preprocessing Pipeline (FYP Prototype)")

    parser.add_argument("--image",      type=Path, default=Path("data/car.jpg"),
                        help="Input car image path")
    parser.add_argument("--video",      type=Path, default=Path("data/car_video.mp4"),
                        help="Input car video path")
    parser.add_argument("--image-out",  type=Path, default=Path("output/images"),
                        help="Folder for processed image outputs")
    parser.add_argument("--video-out",  type=Path, default=Path("output/processed_video.mp4"),
                        help="Path for the processed output video")
    parser.add_argument("--frames-out", type=Path, default=Path("output/video_frames"),
                        help="Folder for sampled video frames")
    parser.add_argument("--part", choices=["a", "b", "all"], default="all",
                        help="Run Part A (image), Part B (video), or all")
    parser.add_argument("--no-display", action="store_true",
                        help="Skip GUI windows (use when running headless)")

    args  = parser.parse_args()
    show  = not args.no_display

    print("=" * 60)
    print("  FYP Preprocessing Pipeline")
    print(f"  Resolution : {RESIZE_WIDTH}×{RESIZE_HEIGHT}")
    print(f"  Gaussian   : kernel={GAUSSIAN_KERNEL}")
    print(f"  Canny      : low={CANNY_LOW}, high={CANNY_HIGH}")
    print("=" * 60)

    if args.part in ("a", "all"):
        if args.image.exists():
            process_image(args.image, args.image_out, show=show)
        else:
            print(f"[Part A] Image not found: {args.image}")
            print("         Run download_samples.py first, or set --image <path>.")

    if args.part in ("b", "all"):
        if args.video.exists():
            process_video(args.video, args.video_out, args.frames_out, show=show)
        else:
            print(f"[Part B] Video not found: {args.video}")
            print("         Run download_samples.py first, or set --video <path>.")

    print("\nDone.")


if __name__ == "__main__":
    main()
