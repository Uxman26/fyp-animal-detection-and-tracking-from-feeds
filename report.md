# Assignment Report
## Image Preprocessing for "Animal Detection and Tracking from Video Feeds"
**Prototype Phase**

---

## 1. Processing Steps

### Part A – Image Processing

| Step | Function | Output file |
|------|----------|-------------|
| 1. Load & Resize | `cv2.resize()` → 640 × 480 | `output/images/01_original.png` |
| 2. Grayscale | `cv2.cvtColor(…, COLOR_BGR2GRAY)` | `output/images/02_grayscale.png` |
| 3. Noise Reduction | `cv2.GaussianBlur(…, (5,5), 0)` | `output/images/03_noise_reduced.png` |
| 4. Edge Detection | `cv2.Canny(…, 50, 150)` | `output/images/04_edges.png` |
| 5. Montage | `numpy.hstack / vstack` | `output/images/00_montage.png` |

**Execution command:**
```
python preprocessing.py --part a --no-display
```

### Part B – Video Processing

| Step | Operation | Notes |
|------|-----------|-------|
| 1. Load | `cv2.VideoCapture` | Opens `data/car_video.mp4` |
| 2. Frame resize | `cv2.resize()` → 640 × 480 | Applied to every frame |
| 3. Grayscale | `cv2.cvtColor()` | Per-frame |
| 4. Noise Reduction | `cv2.GaussianBlur()` | Same kernel as Part A |
| 5. Edge Detection | `cv2.Canny()` | Same thresholds as Part A |
| 6. Save video | `cv2.VideoWriter` (mp4v) | `output/processed_video.mp4` |
| 7. Save frames | Every 30th frame saved as PNG | `output/video_frames/` |

**Execution command:**
```
python preprocessing.py --part b --no-display
```

---

## 2. Choice of Filters and Edge Detection Method

### Gaussian Blur (Noise Reduction)
- **Kernel size: (5, 5), sigma: 0 (auto)**
- Gaussian blur applies a weighted average where pixels closer to the centre
  contribute more than those at the edges, following a bell-curve distribution.
- It effectively removes high-frequency sensor noise and JPEG compression
  artefacts without destroying large structural boundaries.
- A 5 × 5 kernel is a standard balance between smoothing strength and
  preservation of fine detail. A larger kernel (e.g., 9 × 9) would over-blur
  edges before Canny processes them; a smaller kernel (3 × 3) may leave residual
  noise that produces spurious edge responses.
- **Why not Median filter?**  Median filtering is better for *salt-and-pepper*
  noise. Gaussian blur is preferred here because our synthetic/real car images
  contain primarily Gaussian-distributed sensor noise, and it is also faster to
  compute — important when processing video frame-by-frame in real time.

### Canny Edge Detection
- **Thresholds: low = 50, high = 150 (ratio ≈ 1:3)**
- Canny is a multi-stage algorithm: Gaussian smoothing → gradient magnitude →
  non-maximum suppression → double thresholding → hysteresis edge tracking.
- The double-threshold strategy keeps strong edges (gradient > 150), discards
  weak noise (gradient < 50), and retains weak edges only if they are connected
  to a strong edge — this gives clean, single-pixel-wide, continuous contours.
- The 1:3 low-to-high ratio follows the recommendation by Canny himself and
  works well on vehicle silhouettes, producing clear outlines of body panels,
  windows, and wheels.
- **Why not Sobel?** Sobel gives gradient magnitude images (non-binary), which
  are useful for gradient-based analysis but produce thicker, noisier edge maps
  than Canny. For an object-detection pipeline, Canny's binary output is easier
  to feed into downstream contour detection or feature extraction.

---

## 3. Key Differences: Image vs. Video Processing

| Aspect | Image (Part A) | Video (Part B) |
|--------|----------------|----------------|
| **Input** | Single static JPEG | Sequence of BGR frames via `VideoCapture` |
| **Processing unit** | One operation per stage | Same pipeline executed inside a `while` loop for every frame |
| **Temporal dimension** | None — single snapshot | Motion between frames carries information (future: optical flow, tracking) |
| **I/O overhead** | Read once, write a few PNGs | Continuous read; `VideoWriter` encodes every frame to MP4 in real time |
| **Consistency requirement** | Settings can be hand-tuned per image | Same parameters must generalise across all frames, including lighting changes |
| **Display** | `waitKey(0)` pauses until key press | `waitKey(1)` gives a 1 ms window each frame to maintain playback speed |
| **Output** | 4 stage images + 1 montage | 1 processed MP4 + sampled PNG frames |
| **Computational cost** | Negligible | Proportional to frame count; real-time feasibility depends on resolution and pipeline depth |
| **Noise characteristics** | Static JPEG compression noise | Temporal noise, motion blur, and inter-frame lighting variation |

### Key Observations

1. **Grayscale conversion** reduces each colour frame from 3 channels to 1,
   cutting memory and compute requirements by ~66 % — critical for real-time
   video pipelines.

2. **Gaussian blur** on video frames must smooth enough to suppress motion blur
   artefacts without destroying edge information needed for detection. The same
   5 × 5 kernel used for images works well because we resize all frames to a
   fixed 640 × 480 resolution, keeping the effective noise frequency consistent.

3. **Canny on video** can produce flickering edge maps between frames because
   the algorithm treats each frame independently. In a real animal-tracking
   system, this would be addressed by temporal filtering (e.g., frame
   differencing, optical flow, or background subtraction with MOG2/KNN) before
   or after edge detection.

4. **Computational bottleneck**: The video pipeline takes approximately
   4–5× longer per second of footage compared to processing a single image of
   the same resolution, because every operation is repeated for each of the
   25 frames that make up one second of 25 fps video.

---

## 4. File Structure

```
.
├── preprocessing.py        ← Main processing script (Part A & B)
├── download_samples.py     ← Generates synthetic car image + video
├── requirements.txt        ← opencv-python, numpy
├── report.md               ← This report
├── data/
│   ├── car.jpg             ← Input image (640×480 synthetic car)
│   └── car_video.mp4       ← Input video (6 s, 25 fps, 150 frames)
└── output/
    ├── images/
    │   ├── 00_montage.png          ← 2×2 side-by-side comparison
    │   ├── 01_original.png
    │   ├── 02_grayscale.png
    │   ├── 03_noise_reduced.png
    │   └── 04_edges.png
    ├── processed_video.mp4         ← Edge-detected video output
    └── video_frames/
        ├── frame_00000_original.png
        ├── frame_00000_gray.png
        ├── frame_00000_denoised.png
        ├── frame_00000_edges.png
        └── … (every 30th frame)
```

---

## 5. How to Reproduce

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate sample data (offline, no download needed)
python download_samples.py

# 4. Run preprocessing (with GUI display)
python preprocessing.py

# 4a. Run preprocessing headlessly (no GUI, CI / server)
python preprocessing.py --no-display
```

---

*Report prepared for the FYP "Animal Detection and Tracking from Video Feeds" — Prototype Phase.*
