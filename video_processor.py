"""
video_processor.py
------------------
Video I/O and frame annotation.

Sequence Diagram Role: VideoProcessor component
- Opens file / webcam sources
- Reads frames and orchestrates Detect → Track → Draw pipeline
- Draws bounding boxes and persistent IDs on each frame
- Sends annotated frame + stats to UI
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple


class VideoProcessor:
    """Handles video file and webcam input, plus bounding-box rendering."""

    SUPPORTED_FORMATS = (".mp4", ".avi", ".mov", ".mkv", ".wmv")

    def __init__(self):
        self._cap: Optional[cv2.VideoCapture] = None
        self._source_type: Optional[str] = None   # 'file' | 'webcam'

        # Properties populated after open_*()
        self.width: int = 0
        self.height: int = 0
        self.source_fps: float = 0.0
        self.total_frames: int = 0

    # ------------------------------------------------------------------
    # Source management
    # ------------------------------------------------------------------

    def open_file(self, path: str) -> bool:
        """
        Open a video file.

        Args:
            path: absolute or relative path to a video file.

        Returns:
            True if successfully opened.
        """
        self._release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return False
        self._cap = cap
        self._source_type = "file"
        self._read_properties()
        return True

    def open_webcam(self, index: int = 0) -> bool:
        """
        Open a webcam device.

        Args:
            index: OS camera index (0 = default camera).

        Returns:
            True if successfully opened.
        """
        self._release()
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            return False
        self._cap = cap
        self._source_type = "webcam"
        self._read_properties()
        return True

    def read_frame(self) -> tuple:
        """
        Read the next frame.

        Returns:
            (success: bool, frame: np.ndarray | None)
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None
        ret, frame = self._cap.read()
        return ret, frame

    def release(self) -> None:
        self._release()

    def is_webcam(self) -> bool:
        return self._source_type == "webcam"

    @property
    def current_frame_number(self) -> int:
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))

    # ------------------------------------------------------------------
    # Frame annotation (static — called from processing loop)
    # ------------------------------------------------------------------

    @staticmethod
    def draw_tracks(
        frame: np.ndarray,
        tracks: list,
        conf_map: Optional[dict] = None,
    ) -> np.ndarray:
        """
        Draw bounding boxes and unique IDs for all active tracks.

        Args:
            frame    : BGR frame to annotate (modified in-place copy recommended).
            tracks   : list of (track_id, (x1, y1, x2, y2)).
            conf_map : optional {track_id: confidence} to show per-cow confidence.

        Returns:
            Annotated BGR frame.
        """
        for track_id, (x1, y1, x2, y2) in tracks:
            color = VideoProcessor._id_to_color(track_id)

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"Cow #{track_id}"
            if conf_map and track_id in conf_map:
                label += f"  {conf_map[track_id]:.0%}"

            (lw, lh), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            label_y = max(y1, lh + 10)
            cv2.rectangle(
                frame,
                (x1, label_y - lh - 8),
                (x1 + lw + 6, label_y + baseline - 4),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 3, label_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return frame

    @staticmethod
    def draw_overlay(
        frame: np.ndarray,
        cow_count: int,
        avg_conf: float,
        fps: float,
        id_switches: int,
    ) -> np.ndarray:
        """
        Draw a semi-transparent stats box in the top-left corner.

        Satisfies: FR-4 (Display Detection and Tracking Information)
        """
        h, w = frame.shape[:2]
        box_w, box_h = 260, 110
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        lines = [
            (f"Cows Detected : {cow_count}", (78, 204, 163)),
            (f"Avg Confidence: {avg_conf:.1%}", (255, 212, 96)),
            (f"FPS           : {fps:.1f}", (78, 204, 163)),
            (f"ID Switches   : {id_switches}", (255, 212, 96)),
        ]
        for i, (text, color) in enumerate(lines):
            cv2.putText(
                frame,
                text,
                (16, 32 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )

        return frame

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _read_properties(self) -> None:
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.source_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def _release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._source_type = None

    @staticmethod
    def _id_to_color(track_id: int) -> tuple:
        """Map a track ID to a vivid, consistent BGR color via HSV."""
        hue = (track_id * 47) % 180
        hsv = np.uint8([[[hue, 210, 230]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        return int(bgr[0]), int(bgr[1]), int(bgr[2])
