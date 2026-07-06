import numpy as np

try:
    import torch
    _HALF = torch.cuda.is_available()
except ImportError:
    _HALF = False

from deep_sort_realtime.deepsort_tracker import DeepSort


class CowTracker:
    def __init__(self, max_age: int = 30, n_init: int = 3):
        self._max_age = max_age
        self._n_init = n_init
        self._build_tracker()

        self._all_seen_ids: set = set()
        self.id_switches: int = 0   # total new IDs assigned (proxy for re-IDs)

    def update(self, detections: list, frame: np.ndarray) -> list:

        raw_tracks = self._tracker.update_tracks(detections, frame=frame)

        active_tracks = []
        current_ids: set = set()

        for track in raw_tracks:
            if not track.is_confirmed():
                continue

            track_id = int(track.track_id)
            current_ids.add(track_id)

            ltrb = track.to_ltrb()
            x1 = max(0, int(ltrb[0]))
            y1 = max(0, int(ltrb[1]))
            x2 = max(0, int(ltrb[2]))
            y2 = max(0, int(ltrb[3]))
            active_tracks.append((track_id, (x1, y1, x2, y2)))

        new_ids = current_ids - self._all_seen_ids
        self.id_switches += len(new_ids)
        self._all_seen_ids.update(current_ids)

        return active_tracks

    def reset(self) -> None:
        self._build_tracker()
        self._all_seen_ids.clear()
        self.id_switches = 0

    def _build_tracker(self) -> None:
        self._tracker = DeepSort(
            max_age=self._max_age,
            n_init=self._n_init,
            nms_max_overlap=1.0,
            max_cosine_distance=0.3,
            nn_budget=None,
            embedder="mobilenet",
            half=_HALF,
            bgr=True,
        )
