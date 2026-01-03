"""Frame capture module (latest-frame buffer)."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2


class FrameCapture:
    def __init__(self, device: str, width: int, height: int, fps: int):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._latest_frame = None
        self._latest_ts: Optional[float] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        self._cap = cv2.VideoCapture(self.device)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera device: {self.device}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._stopped.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stopped.is_set():
            if self._cap is None:
                break

            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            ts = time.time()
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = ts

    def read_latest(self) -> Tuple[Optional[object], Optional[float]]:
        with self._lock:
            return self._latest_frame, self._latest_ts

    def stop(self) -> None:
        self._stopped.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
