"""
detection_logger.py
-------------------
Stores per-frame detection / tracking records and exports to CSV via Pandas.
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


class DetectionLogger:
    """Thread-safe session log for detections and tracking results."""

    COLUMNS = [
        "timestamp",
        "frame_number",
        "track_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "cow_count",
        "avg_confidence",
        "fps",
        "source_type",
        "source_name",
    ]

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: list[dict] = []
        self.session_started: Optional[datetime] = None
        self.source_type: str = ""
        self.source_name: str = ""

    def start_session(self, source_type: str, source_name: str) -> None:
        with self._lock:
            self._rows.clear()
            self.session_started = datetime.now()
            self.source_type = source_type
            self.source_name = source_name

    def log_frame(
        self,
        frame_number: int,
        tracks: list,
        avg_conf: float,
        fps: float,
    ) -> None:
        ts = datetime.now().isoformat(timespec="seconds")
        base = {
            "timestamp": ts,
            "frame_number": frame_number,
            "cow_count": len(tracks),
            "avg_confidence": round(avg_conf, 4),
            "fps": round(fps, 2),
            "source_type": self.source_type,
            "source_name": self.source_name,
        }

        with self._lock:
            if not tracks:
                self._rows.append({
                    **base,
                    "track_id": None,
                    "x1": None,
                    "y1": None,
                    "x2": None,
                    "y2": None,
                })
                return

            for track_id, (x1, y1, x2, y2) in tracks:
                self._rows.append({
                    **base,
                    "track_id": track_id,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                })

    def to_dataframe(self) -> pd.DataFrame:
        with self._lock:
            if not self._rows:
                return pd.DataFrame(columns=self.COLUMNS)
            return pd.DataFrame(self._rows, columns=self.COLUMNS)

    def export_csv(self, path: str | Path) -> int:
        df = self.to_dataframe()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        return len(df)

    def save_session_log(self, directory: str | Path = "output/logs") -> Optional[Path]:
        if not self.has_data:
            return None

        log_dir = Path(directory)
        log_dir.mkdir(parents=True, exist_ok=True)

        stamp = (self.session_started or datetime.now()).strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(
            c if c.isalnum() or c in "-_" else "_"
            for c in self.source_name
        ) or "session"
        csv_path = log_dir / f"detections_{safe_name}_{stamp}.csv"
        self.export_csv(csv_path)

        summary_path = log_dir / f"session_{safe_name}_{stamp}.txt"
        summary_path.write_text(self.build_summary(csv_path), encoding="utf-8")
        return csv_path

    def build_summary(self, csv_path: Optional[Path] = None) -> str:
        df = self.to_dataframe()
        unique_ids = df["track_id"].dropna().nunique()
        frames = df["frame_number"].nunique() if not df.empty else 0
        started = (
            self.session_started.strftime("%Y-%m-%d %H:%M:%S")
            if self.session_started
            else "unknown"
        )

        lines = [
            "Animal Detection & Tracking — Session Log",
            "=" * 44,
            f"Started:          {started}",
            f"Source type:      {self.source_type or 'unknown'}",
            f"Source name:      {self.source_name or 'unknown'}",
            f"Frames logged:    {frames}",
            f"Detection rows:   {len(df)}",
            f"Unique track IDs: {unique_ids}",
        ]
        if csv_path is not None:
            lines.append(f"CSV export:       {csv_path.resolve()}")
        return "\n".join(lines) + "\n"

    @property
    def has_data(self) -> bool:
        with self._lock:
            return len(self._rows) > 0

    @property
    def row_count(self) -> int:
        with self._lock:
            return len(self._rows)

    def reset(self) -> None:
        with self._lock:
            self._rows.clear()
            self.session_started = None
            self.source_type = ""
            self.source_name = ""
