from __future__ import annotations

import os
import shutil
import subprocess
from typing import ClassVar

import cv2
import numpy as np

from .core import BONES
from .video import Video


# --------------------------------------------------------------------------- overlay
class SkeletonOverlay:
    """Draws the detected skeletons on video frames, one panel per sequence, for visual validation.

    Left hands are blue, right hands red, thumbs yellow, joints white. Each hand is labelled with
    its side and detector confidence at the wrist. Shows 2D positions only: it validates which hand
    is which and how well the skeleton sits on the image, but cannot reveal a mirrored 3D geometry.
    Frames are the ones the backends saw, so for mirrored videos they are un-mirrored.
    """
    COLORS: ClassVar = {"left": (65, 105, 225), "right": (220, 20, 60)}  # RGB
    THUMB = (255, 215, 0)
    THUMB_BONES: ClassVar = {(0, 1), (1, 2), (2, 3), (3, 4)}

    def __init__(self, thickness=2, radius=3, min_conf=0.0):
        self.thickness, self.radius, self.min_conf = thickness, radius, min_conf

    def draw(self, frame_rgb: np.ndarray, dets: dict, title: str = "") -> np.ndarray:
        img = frame_rgb.copy()
        for side, d in dets.items():
            if d.kp2d is None or d.det_conf < self.min_conf or not np.isfinite(d.kp2d).all():
                continue
            pts = [(round(x), round(y)) for x, y in d.kp2d]
            for a, b in BONES:
                color = self.THUMB if (a, b) in self.THUMB_BONES else self.COLORS[side]
                cv2.line(img, pts[a], pts[b], color, self.thickness, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, p, self.radius, (255, 255, 255), -1, cv2.LINE_AA)
            self._text(img, f"{side[0].upper()} {d.det_conf:.2f}", (pts[0][0] + 6, pts[0][1] - 6),
                       self.COLORS[side])
        if title:
            self._text(img, title, (8, 20), (255, 255, 255))
        return img

    @staticmethod
    def _text(img, text, org, color):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    @staticmethod
    def _check(sequences: dict, video_path: str, mirrored: bool):
        for name, seq in sequences.items():
            if seq.meta.get("mirrored", mirrored) != mirrored:
                raise ValueError(f"'{name}' was run with mirrored={seq.meta['mirrored']}, "
                                 f"but mirrored={mirrored} was requested")
            if seq.meta.get("video", video_path) != video_path:
                raise ValueError(f"'{name}' was run on {seq.meta['video']}, not {video_path}")

    def _panel(self, frame, sequences, i):
        panels = [self.draw(frame, seq.frames[i] if i < len(seq) else {}, f"{name}  frame {i}")
                  for name, seq in sequences.items()]
        return np.hstack(panels)

    def render(self, video_path: str, sequences: dict, out_path: str, mirrored: bool = False,
               start: int = 0, end: int | None = None, stride: int = 1, fourcc: str = "avc1") -> str:
        """Write a video with the sequences side by side (one panel each). Returns out_path."""
        self._check(sequences, video_path, mirrored)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with Video(video_path, mirrored=mirrored) as video:
            wants_h264 = fourcc.lower() in {"avc1", "h264"}
            writer = None
            ffmpeg = None
            if wants_h264:
                ffmpeg_exe = shutil.which("ffmpeg")
                if ffmpeg_exe is None:
                    raise RuntimeError(
                        f"could not write H.264 video to {out_path}; ffmpeg was not found"
                    )
                ffmpeg = subprocess.Popen(
                    [ffmpeg_exe, "-loglevel", "error", "-y",
                     "-f", "rawvideo", "-pix_fmt", "bgr24",
                     "-s", f"{video.width * len(sequences)}x{video.height}",
                     "-r", str(video.fps / stride), "-i", "-",
                     "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart", out_path],
                    stdin=subprocess.PIPE,
                )
            else:
                writer = cv2.VideoWriter(
                    out_path, cv2.VideoWriter_fourcc(*fourcc), video.fps / stride,
                    (video.width * len(sequences), video.height)
                )
                if not writer.isOpened():
                    writer.release()
                    raise RuntimeError(f"could not open a video writer for {out_path} (fourcc={fourcc})")
            try:
                for i, frame in enumerate(video):
                    if end is not None and i >= end:
                        break
                    if i >= start and (i - start) % stride == 0:
                        panel = cv2.cvtColor(self._panel(frame, sequences, i), cv2.COLOR_RGB2BGR)
                        if ffmpeg is None:
                            assert writer is not None
                            writer.write(panel)
                        else:
                            assert ffmpeg.stdin is not None
                            ffmpeg.stdin.write(np.ascontiguousarray(panel).tobytes())
            finally:
                if writer is not None:
                    writer.release()
                if ffmpeg is not None:
                    assert ffmpeg.stdin is not None
                    ffmpeg.stdin.close()
                    if ffmpeg.wait() != 0:
                        raise RuntimeError(f"ffmpeg failed while writing H.264 video to {out_path}")
        return out_path

    def render_frames(self, video_path: str, sequences: dict, indices, mirrored: bool = False) -> list:
        """RGB panels (sequences side by side) for the given frame indices, in the order requested."""
        self._check(sequences, video_path, mirrored)
        wanted, found = set(indices), {}
        with Video(video_path, mirrored=mirrored) as video:
            for i, frame in enumerate(video):
                if i in wanted:
                    found[i] = self._panel(frame, sequences, i)
                if len(found) == len(wanted):
                    break
        missing = wanted - found.keys()
        if missing:
            raise IndexError(f"frames not in video: {sorted(missing)}")
        return [found[i] for i in indices]
