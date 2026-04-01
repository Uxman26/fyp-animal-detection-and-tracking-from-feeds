"""
performance_monitor.py
----------------------
Tracks runtime performance metrics.

Sequence Diagram Role: PerformanceMonitor component
- Receives 'Calculate FPS' call from VideoProcessor
- Returns smoothed FPS value
- Also exposes frame count for UI overlay
"""

import time
import collections
from typing import Optional


class PerformanceMonitor:
    """
    Rolling-window FPS calculator and frame counter.

    Uses a deque of recent frame durations to produce a smooth FPS reading
    that doesn't jump wildly frame-to-frame.
    """

    def __init__(self, smoothing_window: int = 30):
        """
        Args:
            smoothing_window: number of recent frames used to average FPS.
        """
        self._frame_times: collections.deque = collections.deque(
            maxlen=smoothing_window
        )
        self._frame_start: Optional[float] = None
        self.total_frames: int = 0

    # ------------------------------------------------------------------
    # Frame timing
    # ------------------------------------------------------------------

    def start_frame(self) -> None:
        """Call at the start of each frame's processing."""
        self._frame_start = time.perf_counter()

    def end_frame(self) -> None:
        """Call after a frame has been fully processed."""
        if self._frame_start is not None:
            elapsed = time.perf_counter() - self._frame_start
            self._frame_times.append(elapsed)
            self.total_frames += 1
            self._frame_start = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def fps(self) -> float:
        """Smoothed frames-per-second over the recent window."""
        if not self._frame_times:
            return 0.0
        avg = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / avg if avg > 0 else 0.0

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all counters (call between video sources)."""
        self._frame_times.clear()
        self._frame_start = None
        self.total_frames = 0
