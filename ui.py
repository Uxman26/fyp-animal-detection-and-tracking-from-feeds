import sys
import threading
import queue
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QSlider, QComboBox, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QSizePolicy,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QPalette

from detector import CowDetector
from tracker import CowTracker
from performance_monitor import PerformanceMonitor
from video_processor import VideoProcessor
from detection_logger import DetectionLogger


BG      = "#1a1a2e"
PANEL   = "#16213e"
ACCENT  = "#0f3460"
DANGER  = "#e94560"
GREEN   = "#4ecca3"
YELLOW  = "#ffd460"
FG      = "#ffffff"
FG_DIM  = "#8888aa"
BORDER  = "#2a2a4e"


def _style(widget: QWidget, bg: str, fg: str = FG,
           bold: bool = False, size: int = 9) -> None:
    weight = "bold" if bold else "normal"
    widget.setStyleSheet(
        f"background-color:{bg}; color:{fg}; "
        f"font-weight:{weight}; font-size:{size}pt;"
    )

class _Bridge(QObject):
    frame_ready  = pyqtSignal(np.ndarray)
    stats_update = pyqtSignal(int, float, float, int, int)   # count,conf,fps,sw,frames
    video_ended  = pyqtSignal()


class CowTrackingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "Animal Detection & Tracking System  |  YOLOv8 + DeepSORT")
        self.setMinimumSize(1140, 700)
        self.resize(1200, 720)

        # ── Core components ───────────────────────────────────────────────────
        self.detector   = CowDetector(confidence=0.5)
        self.tracker    = CowTracker()
        self.monitor    = PerformanceMonitor()
        self.video_proc = VideoProcessor()
        self.logger     = DetectionLogger()
        self._session_source = ""

        # ── Processing state ──────────────────────────────────────────────────
        self._running = False
        self._paused  = False
        self._thread: Optional[threading.Thread] = None
        self._frame_q: queue.Queue = queue.Queue(maxsize=3)

        # ── Signal bridge ─────────────────────────────────────────────────────
        self._bridge = _Bridge()
        self._bridge.frame_ready.connect(self._render_frame)
        self._bridge.stats_update.connect(self._update_stats)
        self._bridge.video_ended.connect(self._on_video_ended)

        self._build_ui()
        self._apply_global_style()

    def _apply_global_style(self):
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {BG}; }}
            QWidget      {{ background-color: {BG}; color: {FG}; }}
            QLabel       {{ background-color: transparent; }}
            QComboBox    {{
                background-color: {ACCENT}; color: {FG};
                border: 1px solid {BORDER}; padding: 4px; border-radius: 4px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {ACCENT}; color: {FG};
                selection-background-color: {DANGER};
            }}
            QSlider::groove:horizontal {{
                height: 4px; background: {BORDER}; border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {GREEN}; width: 14px; height: 14px;
                margin: -5px 0; border-radius: 7px;
            }}
            QSlider::sub-page:horizontal {{ background: {GREEN}; border-radius: 2px; }}
            QFrame[frameShape="4"] {{ color: {BORDER}; }}
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._make_title_bar())

        body = QHBoxLayout()
        body.setContentsMargins(10, 10, 10, 10)
        body.setSpacing(8)
        body.addWidget(self._make_video_panel(), stretch=3)
        body.addWidget(self._make_right_panel(), stretch=1)

        body_widget = QWidget()
        body_widget.setLayout(body)
        body_widget.setStyleSheet(f"background-color:{BG};")
        root_layout.addWidget(body_widget, stretch=1)

        root_layout.addWidget(self._make_status_bar())

    # ── Title bar ──────────────────────────────────────────────────────────────
    def _make_title_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(48)
        bar.setStyleSheet(f"background-color:{ACCENT};")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 0, 20, 0)

        title = QLabel("  Animal Detection & Tracking System")
        title.setStyleSheet(
            f"color:{FG}; font-size:15pt; font-weight:bold; background:transparent;")
        layout.addWidget(title)
        layout.addStretch()

        sub = QLabel("FYP | Image Processing  ")
        sub.setStyleSheet(f"color:{FG_DIM}; font-size:9pt; background:transparent;")
        layout.addWidget(sub)

        tag = QLabel("YOLOv8 + DeepSORT  ")
        tag.setStyleSheet(f"color:{GREEN}; font-size:9pt; background:transparent;")
        layout.addWidget(tag)

        return bar

    # ── Video panel ────────────────────────────────────────────────────────────
    def _make_video_panel(self) -> QWidget:
        outer = QWidget()
        outer.setStyleSheet(f"background-color:{PANEL}; border-radius:6px;")
        layout = QVBoxLayout(outer)
        layout.setContentsMargins(6, 6, 6, 6)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color:#000000;")
        self.video_label.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.video_label)

        self._show_placeholder()
        return outer

    # ── Right panel ────────────────────────────────────────────────────────────
    def _make_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(270)
        panel.setStyleSheet(f"background-color:{PANEL}; border-radius:6px;")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 14, 10, 14)
        layout.setSpacing(6)

        layout.addWidget(self._make_stats_section())
        layout.addWidget(self._hline())
        layout.addWidget(self._make_controls_section())
        layout.addWidget(self._hline())
        layout.addWidget(self._make_settings_section())
        layout.addStretch()

        return panel

    def _hline(self) -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet(f"color:{BORDER};")
        return line

    # ── Stats section ──────────────────────────────────────────────────────────
    def _make_stats_section(self) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background:transparent;")
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        hdr = QLabel("Detection Statistics")
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setStyleSheet(
            f"color:{GREEN}; font-size:9pt; font-weight:bold; background:transparent;")
        layout.addWidget(hdr)

        grid = QGridLayout()
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setSpacing(4)

        stats_def = [
            ("Cows Detected",  "0",    GREEN),
            ("Avg Confidence", "0.0%", YELLOW),
            ("FPS",            "0.0",  GREEN),
            ("ID Switches",    "0",    YELLOW),
            ("Total Frames",   "0",    FG),
        ]
        self._stat_labels = {}

        for i, (name, default, color) in enumerate(stats_def):
            lbl = QLabel(name + ":")
            lbl.setStyleSheet(
                f"color:{FG_DIM}; font-size:9pt; background:transparent;")
            val = QLabel(default)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val.setStyleSheet(
                f"color:{color}; font-size:12pt; font-weight:bold; background:transparent;")
            grid.addWidget(lbl, i, 0)
            grid.addWidget(val, i, 1)
            self._stat_labels[name] = val

        layout.addLayout(grid)
        return w

    # ── Controls section ───────────────────────────────────────────────────────
    def _make_controls_section(self) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background:transparent;")
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(6)

        hdr = QLabel("Controls")
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setStyleSheet(
            f"color:{GREEN}; font-size:9pt; font-weight:bold; background:transparent;")
        layout.addWidget(hdr)

        def make_btn(text, color, slot):
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(38)
            b.setStyleSheet(f"""
                QPushButton {{
                    background-color:{color}; color:{FG};
                    font-size:10pt; font-weight:bold;
                    border:none; border-radius:4px;
                }}
                QPushButton:hover   {{ background-color:{color}cc; }}
                QPushButton:disabled{{ background-color:#444466; color:#666688; }}
            """)
            b.clicked.connect(slot)
            return b

        self.btn_upload = make_btn("Upload Video",  DANGER,   self._upload_video)
        self.btn_webcam = make_btn("Start Webcam",  ACCENT,   self._start_webcam)
        self.btn_pause  = make_btn("Pause",         ACCENT,   self._toggle_pause)
        self.btn_stop   = make_btn("Stop",          "#444466", self._stop_source)
        self.btn_export = make_btn("Export CSV",    GREEN,    self._export_csv)

        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_export.setEnabled(False)

        for b in (self.btn_upload, self.btn_webcam, self.btn_pause,
                  self.btn_stop, self.btn_export):
            layout.addWidget(b)

        return w

    # ── Settings section ───────────────────────────────────────────────────────
    def _make_settings_section(self) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background:transparent;")
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(4)

        hdr = QLabel("Settings")
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setStyleSheet(
            f"color:{GREEN}; font-size:9pt; font-weight:bold; background:transparent;")
        layout.addWidget(hdr)

        # Confidence
        conf_row = QHBoxLayout()
        conf_lbl = QLabel("Detection Confidence:")
        conf_lbl.setStyleSheet(
            f"color:{FG_DIM}; font-size:9pt; background:transparent;")
        self.conf_val_lbl = QLabel("50%")
        self.conf_val_lbl.setStyleSheet(
            f"color:{YELLOW}; font-size:9pt; font-weight:bold; background:transparent;")
        conf_row.addWidget(conf_lbl)
        conf_row.addStretch()
        conf_row.addWidget(self.conf_val_lbl)
        layout.addLayout(conf_row)

        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 95)
        self.conf_slider.setValue(50)
        self.conf_slider.valueChanged.connect(self._on_conf_change)
        layout.addWidget(self.conf_slider)

        # Model selector
        model_lbl = QLabel("YOLO Model:")
        model_lbl.setStyleSheet(
            f"color:{FG_DIM}; font-size:9pt; background:transparent;")
        layout.addWidget(model_lbl)

        self.model_combo = QComboBox()
        self.model_combo.addItems(
            ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"])
        self.model_combo.currentTextChanged.connect(self._on_model_change)
        layout.addWidget(self.model_combo)

        return w

    # ── Status bar ─────────────────────────────────────────────────────────────
    def _make_status_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(30)
        bar.setStyleSheet(f"background-color:{ACCENT};")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 0, 16, 0)

        self.status_lbl = QLabel(
            "Ready — upload a video file or start webcam to begin.")
        self.status_lbl.setStyleSheet(
            f"color:{FG}; font-size:9pt; background:transparent;")
        layout.addWidget(self.status_lbl)

        return bar

    def _on_conf_change(self, value: int):
        pct = value / 100.0
        self.conf_val_lbl.setText(f"{value}%")
        self.detector.set_confidence(pct)

    def _on_model_change(self, model_name: str):
        self.status_lbl.setText(f"Loading model: {model_name} …")
        QApplication.processEvents()
        self.detector.load_model(model_name)
        self.status_lbl.setText(f"Model loaded: {model_name}")

    def _upload_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "",
            "Video files (*.mp4 *.avi *.mov *.mkv *.wmv);;All files (*.*)"
        )
        if not path:
            return

        self._stop_and_wait()

        if not self.video_proc.open_file(path):
            QMessageBox.critical(self, "Error", f"Cannot open:\n{path}")
            return

        fname = Path(path).name
        self._session_source = fname
        self.status_lbl.setText(
            f"Loaded: {fname}  "
            f"({self.video_proc.width}×{self.video_proc.height} "
            f"@ {self.video_proc.source_fps:.1f} fps)"
        )
        self._start_processing("file", fname)

    def _start_webcam(self):
        self._stop_and_wait()

        if not self.video_proc.open_webcam(0):
            QMessageBox.critical(
                self, "Webcam Error",
                "Cannot access webcam.\n"
                "Make sure a camera is connected and not in use."
            )
            return

        self._session_source = "webcam_0"
        self.status_lbl.setText(
            f"Webcam active  "
            f"({self.video_proc.width}×{self.video_proc.height})"
        )
        self._start_processing("webcam", self._session_source)

    def _toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            self.btn_pause.setText("Resume")
            self.status_lbl.setText("Paused.")
        else:
            self.btn_pause.setText("Pause")
            self.status_lbl.setText("Resumed — processing…")

    def _stop_source(self):
        self._stop_and_wait()
        self._on_stopped_ui()
        saved = self.logger.save_session_log()
        if saved:
            self.status_lbl.setText(
                f"Stopped. Log saved → {saved.name}  "
                f"({self.logger.row_count} rows)"
            )
        else:
            self.status_lbl.setText("Stopped.  Ready for new input.")

    def closeEvent(self, event):
        self._stop_and_wait()
        event.accept()

    def _start_processing(self, source_type: str, source_name: str):
        self._running = True
        self._paused  = False

        self.tracker.reset()
        self.monitor.reset()
        self.logger.start_session(source_type, source_name)
        self.btn_export.setEnabled(False)
        self._set_buttons_running()

        self._thread = threading.Thread(
            target=self._processing_loop, daemon=True)
        self._thread.start()

    def _processing_loop(self):
        while self._running:
            if self._paused:
                time.sleep(0.04)
                continue

            self.monitor.start_frame()
            ok, frame = self.video_proc.read_frame()

            if not ok:
                if not self.video_proc.is_webcam():
                    break
                continue

            # ── Detect ───────────────────────────────────────────────────────
            detections, avg_conf = self.detector.detect(frame)

            # ── Track ────────────────────────────────────────────────────────
            tracks = self.tracker.update(detections, frame)

            # ── Annotate ─────────────────────────────────────────────────────
            annotated = VideoProcessor.draw_tracks(frame.copy(), tracks)
            annotated = VideoProcessor.draw_overlay(
                annotated,
                cow_count=len(tracks),
                avg_conf=avg_conf,
                fps=self.monitor.fps,
                id_switches=self.tracker.id_switches,
            )

            self.monitor.end_frame()

            self.logger.log_frame(
                self.monitor.total_frames,
                tracks,
                avg_conf,
                self.monitor.fps,
            )

            # ── Emit signals (thread-safe Qt mechanism) ───────────────────────
            self._bridge.frame_ready.emit(annotated)
            self._bridge.stats_update.emit(
                len(tracks),
                avg_conf,
                self.monitor.fps,
                self.tracker.id_switches,
                self.monitor.total_frames,
            )

        if self._running:
            self._running = False
            self._bridge.video_ended.emit()

    def _render_frame(self, frame: np.ndarray):
        """Convert BGR numpy frame to QPixmap and display it."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)

        # Scale to label size, preserving aspect ratio
        label_size = self.video_label.size()
        pixmap = pixmap.scaled(
            label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        self.video_label.setPixmap(pixmap)

    def _update_stats(self, count: int, conf: float, fps: float,
                      id_sw: int, frames: int):
        self._stat_labels["Cows Detected"].setText(str(count))
        self._stat_labels["Avg Confidence"].setText(f"{conf:.1%}")
        self._stat_labels["FPS"].setText(f"{fps:.1f}")
        self._stat_labels["ID Switches"].setText(str(id_sw))
        self._stat_labels["Total Frames"].setText(str(frames))
        if self.logger.has_data:
            self.btn_export.setEnabled(True)

    def _export_csv(self):
        if not self.logger.has_data:
            QMessageBox.information(
                self, "Export CSV",
                "No detection data yet.\n"
                "Process a video or webcam session first.",
            )
            return

        default_name = f"detections_{self._session_source or 'session'}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Detections to CSV", default_name,
            "CSV files (*.csv);;All files (*.*)",
        )
        if not path:
            return

        if not path.lower().endswith(".csv"):
            path += ".csv"

        try:
            rows = self.logger.export_csv(path)
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
            return

        self.status_lbl.setText(
            f"Exported {rows} rows → {Path(path).name}"
        )
        QMessageBox.information(
            self, "Export Complete",
            f"Saved {rows} detection rows to:\n{path}",
        )

    def _on_video_ended(self):
        self._on_stopped_ui()
        saved = self.logger.save_session_log()
        if saved:
            self.status_lbl.setText(
                f"Video finished.  "
                f"{self.monitor.total_frames} frames processed.  "
                f"Log saved → {saved.name}"
            )
        else:
            self.status_lbl.setText(
                f"Video finished.  "
                f"{self.monitor.total_frames} frames processed.  "
                f"Total IDs assigned: {self.tracker.id_switches}"
            )

    # =========================================================================
    # State helpers
    # =========================================================================

    def _stop_and_wait(self):
        self._running = False
        self._paused  = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self.video_proc.release()

    def _on_stopped_ui(self):
        self._set_buttons_idle()
        self._show_placeholder()

    def _set_buttons_running(self):
        self.btn_upload.setEnabled(False)
        self.btn_webcam.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("Pause")
        self.btn_stop.setEnabled(True)
        self.btn_stop.setStyleSheet(self.btn_stop.styleSheet().replace(
            "#444466", DANGER))

    def _set_buttons_idle(self):
        self.btn_upload.setEnabled(True)
        self.btn_webcam.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("Pause")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet(self.btn_stop.styleSheet().replace(
            DANGER, "#444466"))
        self.btn_export.setEnabled(self.logger.has_data)

    def _show_placeholder(self):
        w = self.video_label.width() or 800
        h = self.video_label.height() or 500
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(img, "No Video Source",
                    (w // 2 - 130, h // 2 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (42, 42, 85), 2)
        cv2.putText(img, "Upload a video file or start webcam",
                    (w // 2 - 200, h // 2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (34, 34, 68), 2)
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg))
