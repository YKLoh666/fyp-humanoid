from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- video
class Video:
    """Frame source. Yields RGB frames by default. Use as a context manager.

    mirrored=True means the video was recorded flipped left-right (selfie view). Frames are then
    flipped back, so every backend sees a normal view and "left"/"right" mean the physical hands.
    Pixel coordinates (bbox) are then in the un-mirrored frame.
    """

    def __init__(self, path: str | Path, rgb: bool = True, mirrored: bool = False):
        self.path, self.rgb, self.mirrored = str(path), rgb, mirrored
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video file: {path}")
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.frame_count <= 0 or self.fps <= 0 or self.width <= 0 or self.height <= 0:
            self.close()
            raise ValueError(f"Invalid video metadata: frames={self.frame_count}, fps={self.fps}, "
                             f"size=({self.width}, {self.height}): {path}")

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self.cap.read()
            if not ok:
                return
            if self.mirrored:
                frame = cv2.flip(frame, 1)
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if self.rgb else frame

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
