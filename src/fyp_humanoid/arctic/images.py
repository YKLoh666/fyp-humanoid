from __future__ import annotations

import os
import re
from pathlib import Path

import cv2

ARCTIC_FPS = 30.0

# --------------------------------------------------------------------------- frame source
def _natural_key(path: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(path))]


class ImageSequence:
    """Frames from a list of image files, yielded as RGB arrays.

    Same interface as hand_pipeline.Video (context manager, iterable, fps / width / height /
    frame_count / path), so HandEstimator can run on it. Images are NOT resized, so pixel
    coordinates stay those of the files. width/height come from the first image; pass strict_size=True
    to fail instead of continuing if the images differ in size.

    frame_ids: GT frame index of each image (set by ArcticSequence.image_sequence).
    cropped:   True if the files are ARCTIC crops (set by ArcticSequence.image_sequence), else None/False.
    """

    def __init__(self, paths, fps: float = ARCTIC_FPS, rgb: bool = True, mirrored: bool = False,
                 label: str | None = None, strict_size: bool = False,
                 frame_ids=None, cropped: bool | None = None):
        self.paths = [str(p) for p in paths]
        if not self.paths:
            raise ValueError("no images given")
        if frame_ids is not None and len(frame_ids) != len(self.paths):
            raise ValueError(f"{len(frame_ids)} frame_ids for {len(self.paths)} images")
        first = cv2.imread(self.paths[0])
        if first is None:
            raise ValueError(f"could not read image: {self.paths[0]}")
        self.rgb, self.mirrored, self.fps, self.strict_size = rgb, mirrored, float(fps), strict_size
        self.height, self.width = first.shape[:2]
        self.frame_count = len(self.paths)
        self.path = label or str(Path(self.paths[0]).parent)
        self.frame_ids = None if frame_ids is None else [int(f) for f in frame_ids]
        self.cropped = cropped

    @classmethod
    def from_dir(cls, directory, pattern: str = "*.jpg", **kwargs) -> ImageSequence:
        """All matching images in a directory, in numeric filename order (2.jpg before 10.jpg)."""
        paths = sorted(map(str, Path(directory).glob(pattern)), key=_natural_key)
        if not paths:
            raise FileNotFoundError(f"no files matching {pattern} in {directory}")
        return cls(paths, **kwargs)

    def __iter__(self):
        for p in self.paths:
            frame = cv2.imread(p)
            if frame is None:
                raise OSError(f"could not read image: {p}")
            if self.strict_size and frame.shape[:2] != (self.height, self.width):
                raise ValueError(f"{p} is {frame.shape[1]}x{frame.shape[0]}, expected {self.width}x{self.height}")
            if self.mirrored:
                frame = cv2.flip(frame, 1)
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if self.rgb else frame

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
