from ultralytics import YOLO
import numpy as np


class CowDetector:
    COW_CLASS_ID = 19  # class 19 = 'cow'

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.5):
        self.model = YOLO(model_path)
        self.confidence = confidence
    
    def detect(self, frame: np.ndarray) -> tuple:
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
        self.confidence = max(0.1, min(0.95, float(confidence)))

    def load_model(self, model_path: str) -> None:
        self.model = YOLO(model_path)
