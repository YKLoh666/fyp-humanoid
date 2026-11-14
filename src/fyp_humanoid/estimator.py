from __future__ import annotations

import os
import time

import numpy as np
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
        inference_ms = []
        is_path = isinstance(video_path, (str, os.PathLike))
        source = Video(video_path, mirrored=mirrored) if is_path else video_path
        with source as video:
            print(f"{self.backend.name}: {video_path}, {video.frame_count} frames, "
                  f"{video.fps:.1f} fps, {video.width}x{video.height}, mirrored={mirrored}")
            self.backend.start(video.fps, (video.width, video.height))
            try:
                for frame in tqdm(video, total=video.frame_count, desc="Processing frames"):
                    started = time.perf_counter()
                    frames.append(self.backend.predict(frame))
                    inference_ms.append((time.perf_counter() - started) * 1000.0)
            finally:
                self.backend.finish()
            fps, size = video.fps, (video.width, video.height)
        if len(frames) != video.frame_count:
            print(f"warning: container reported {video.frame_count} frames, decoded {len(frames)}")
        frame_ids = getattr(video, "frame_ids", None)
        if frame_ids is None:
            frame_ids = list(range(len(frames)))
        else:
            frame_ids = list(frame_ids[:len(frames)])
        timestamps = np.asarray(frame_ids, dtype=np.float64) / fps
        dropped_frames = max(int(video.frame_count) - len(frames), 0)
        meta = {"video": str(video.path), "mirrored": video.mirrored, **self.backend.params(),
                "frames": frame_ids, "expected_frames": int(video.frame_count),
                "decoded_frames": len(frames), "dropped_frames": dropped_frames}
        return HandSequence(
            self.backend.name, fps, size, frames, meta=meta,
            timing={"frame_id": np.asarray(frame_ids, dtype=np.int64),
                    "timestamp_s": timestamps, "inference_ms": np.asarray(inference_ms)},
            dropped_frames=dropped_frames,
        )
