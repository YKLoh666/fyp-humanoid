from __future__ import annotations

import os

from tqdm.auto import tqdm

from .backends.base import HandBackend
from .sequence import HandSequence
from .video import Video


# --------------------------------------------------------------------------- estimator
class HandEstimator:
    """Runs a backend over a video and returns a HandSequence."""

    def __init__(self, backend: HandBackend):
        self.backend = backend

    def run(self, video_path: str, mirrored: bool = False) -> HandSequence:
        frames = []
        is_path = isinstance(video_path, (str, os.PathLike))
        source = Video(video_path, mirrored=mirrored) if is_path else video_path
        with source as video:
            print(f"{self.backend.name}: {video_path}, {video.frame_count} frames, "
                  f"{video.fps:.1f} fps, {video.width}x{video.height}, mirrored={mirrored}")
            self.backend.start(video.fps, (video.width, video.height))
            try:
                for frame in tqdm(video, total=video.frame_count, desc="Processing frames"):
                    frames.append(self.backend.predict(frame))
            finally:
                self.backend.finish()
            fps, size = video.fps, (video.width, video.height)
        if len(frames) != video.frame_count:
            print(f"warning: container reported {video.frame_count} frames, decoded {len(frames)}")
        meta = {"video": str(video.path), "mirrored": video.mirrored, **self.backend.params()}
        if getattr(video, "frame_ids", None) is not None:
            meta["frames"] = video.frame_ids
        return HandSequence(self.backend.name, fps, size, frames, meta=meta)
