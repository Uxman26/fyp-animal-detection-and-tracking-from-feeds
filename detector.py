"""
detector.py
-----------
YOLOv8-based cow detector.

Sequence Diagram Role: YOLO component
- Receives frames from VideoProcessor
- Returns bounding boxes + confidence scores
"""

from ultralytics import YOLO
import numpy as np


class CowDetector:
    """
    Wraps YOLOv8 for cow detection.

    Uses COCO pretrained weights by default — COCO class 19 is 'cow',
    so no custom training is needed for basic operation.  Fine-tune on
    MultiCamCows2024 for improved farm-specific accuracy.
    """

    COW_CLASS_ID = 19  # COCO dataset: class 19 = 'cow'

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.5):
        """
        Args:
            model_path: Path to .pt weights file or a standard YOLOv8 model name.
            confidence: Minimum detection confidence threshold (0.1 – 0.95).
        """
        self.model = YOLO(model_path)
        self.confidence = confidence

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> tuple:
        """
        Detect cows in a single BGR frame.

        Returns
        -------
        detections : list of ([x, y, w, h], conf, 'cow')
            Format expected by deep-sort-realtime.
        avg_confidence : float
            Mean confidence across all detections (0.0 if none).
        """
        results = self.model(
            frame,
            conf=self.confidence,
            classes=[self.COW_CLASS_ID],
            verbose=False,
        )

        detections = []
        confidences = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                w = x2 - x1
                h = y2 - y1
                detections.append(([x1, y1, w, h], conf, "cow"))
                confidences.append(conf)

        avg_conf = float(np.mean(confidences)) if confidences else 0.0
        return detections, avg_conf

    def set_confidence(self, confidence: float) -> None:
        """Update the detection confidence threshold at runtime."""
        self.confidence = max(0.1, min(0.95, float(confidence)))

    def load_model(self, model_path: str) -> None:
        """Swap the underlying YOLO model without recreating the detector."""
        self.model = YOLO(model_path)
