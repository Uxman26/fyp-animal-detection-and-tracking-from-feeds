import argparse
import cv2
from pathlib import Path

RESIZE_WIDTH = 640
RESIZE_HEIGHT = 480
GAUSSIAN_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150


def resize_image(img):
    return cv2.resize(img, (RESIZE_WIDTH, RESIZE_HEIGHT))


def to_grayscale(img):
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def reduce_noise(img):
    return cv2.GaussianBlur(img, GAUSSIAN_KERNEL, 0)


def detect_edges(img):
    return cv2.Canny(img, CANNY_LOW, CANNY_HIGH)


def process_image(input_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(input_path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {input_path}")
    img = resize_image(img)
    cv2.imwrite(str(output_dir / "01_original.png"), img)
    gray = to_grayscale(img)
    cv2.imwrite(str(output_dir / "02_grayscale.png"), gray)
    denoised = reduce_noise(gray)
    cv2.imwrite(str(output_dir / "03_noise_reduced.png"), denoised)
    edges = detect_edges(denoised)
    cv2.imwrite(str(output_dir / "04_edges.png"), edges)
    cv2.imshow("Original", img)
    cv2.imshow("Grayscale", gray)
    cv2.imshow("Noise Reduced", denoised)
    cv2.imshow("Edges", edges)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(input_path, output_path, output_frames_dir):
    output_frames_dir = Path(output_frames_dir)
    output_frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot load video: {input_path}")
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (RESIZE_WIDTH, RESIZE_HEIGHT), False)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = resize_image(frame)
        gray = to_grayscale(frame)
        denoised = reduce_noise(gray)
        edges = detect_edges(denoised)
        writer.write(edges)
        if frame_idx % 30 == 0:
            cv2.imwrite(str(output_frames_dir / f"frame_{frame_idx:05d}_denoised.png"), denoised)
            cv2.imwrite(str(output_frames_dir / f"frame_{frame_idx:05d}_edges.png"), edges)
        cv2.imshow("Original", frame)
        cv2.imshow("Processed", edges)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        frame_idx += 1
    cap.release()
    writer.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("data/car.jpg"), help="Input car image path")
    parser.add_argument("--video", type=Path, default=Path("data/car_video.mp4"), help="Input car video path")
    parser.add_argument("--image-out", type=Path, default=Path("output/images"), help="Processed images folder")
    parser.add_argument("--video-out", type=Path, default=Path("output/processed_video.mp4"), help="Processed video path")
    parser.add_argument("--frames-out", type=Path, default=Path("output/video_frames"), help="Video frames folder")
    parser.add_argument("--part", choices=["a", "b", "all"], default="all", help="Run part A (image), B (video), or all")
    args = parser.parse_args()
    if args.part in ("a", "all"):
        if args.image.exists():
            process_image(args.image, args.image_out)
        else:
            print(f"Image not found: {args.image}. Place a car image at this path or set --image.")
    if args.part in ("b", "all"):
        if args.video.exists():
            process_video(args.video, args.video_out, args.frames_out)
        else:
            print(f"Video not found: {args.video}. Place a car video at this path or set --video.")


if __name__ == "__main__":
    main()
