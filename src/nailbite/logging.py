"""Episode logging utilities."""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import cv2


class EpisodeLogger:
    def __init__(
        self,
        log_dir: str,
        save_thumbnails: bool,
        thumbnail_format: str,
        positive_subdir: str,
        candidate_subdir: str,
    ):
        self.log_dir = log_dir
        self.save_thumbnails = save_thumbnails
        self.thumbnail_format = thumbnail_format
        self.positive_dir = os.path.join(self.log_dir, positive_subdir)
        self.candidate_dir = os.path.join(self.log_dir, candidate_subdir)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.positive_dir, exist_ok=True)
        os.makedirs(self.candidate_dir, exist_ok=True)
        self._log_path = os.path.join(self.log_dir, "events.jsonl")

    def log_event(self, event: dict) -> None:
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def save_thumbnail(
        self,
        frame,
        label: str,
        ts: Optional[float] = None,
        subdir: Optional[str] = None,
    ) -> Optional[str]:
        if not self.save_thumbnails or frame is None:
            return None
        ts = ts or time.time()
        name = f"{label}_{int(ts * 1000)}.{self.thumbnail_format}"
        base_dir = self.log_dir
        if subdir == "positive":
            base_dir = self.positive_dir
        elif subdir == "candidate":
            base_dir = self.candidate_dir
        path = os.path.join(base_dir, name)
        cv2.imwrite(path, frame)
        return path
