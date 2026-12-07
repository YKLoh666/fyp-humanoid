"""Fill the gaps of a hand estimate so that it can be retargeted, and mark the frames it cannot be trusted in.

A video estimate misses a hand in some frames (not detected, hidden by the bottle): hand_motion
marks them invalid and leaves NaN, which the retargeter refuses. ``fill_gaps``:

* a gap of at most ``max_gap`` frames between two detections is interpolated linearly and trusted;
* a longer gap is interpolated (inside the sequence) or holds the nearest detection (at its ends),
  only so that every frame is finite; those frames are marked unreliable.

A demonstration's segment is used with the estimated hands only if its hand is reliable in every
frame of the segment's window (``reliable_window``), see ``simulation/demos.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_GAP = 5  # frames (1/6 s at 30 Hz)


@dataclass(frozen=True)
class GapReport:
    frames: int
    detected: int  # valid input frames
    interpolated: int  # short gaps filled and trusted
    unreliable: int  # frames of long gaps or before the first / after the last detection

    @property
    def coverage(self) -> float:
        return (self.frames - self.unreliable) / max(self.frames, 1)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (first, last) runs of True."""
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    changes = np.flatnonzero(np.diff(padded.astype(int)))
    return [(int(first), int(end) - 1) for first, end in zip(changes[::2], changes[1::2])]


def fill_gaps(points: np.ndarray, valid: np.ndarray | None = None, max_gap: int = MAX_GAP) -> tuple[np.ndarray, np.ndarray, GapReport]:
    """(T, ...) points with every frame finite, the (T,) reliable mask and a report.

    ``valid``: the estimate's own mask; frames with any non-finite value count as invalid too."""
    points = np.asarray(points, dtype=np.float64)
    frames = len(points)
    finite = np.isfinite(points.reshape(frames, -1)).all(axis=1)
    detected = finite if valid is None else (np.asarray(valid, dtype=bool) & finite)
    if not detected.any():
        raise ValueError("the hand is never detected")
    filled = points.copy()
    reliable = detected.copy()
    known = np.flatnonzero(detected)
    interpolated = 0
    for first, last in _runs(~detected):
        before, after = first - 1, last + 1
        inside = before >= 0 and after < frames
        if inside:
            weights = (np.arange(first, last + 1) - before) / (after - before)
            shape = (-1,) + (1,) * (points.ndim - 1)
            filled[first : last + 1] = (1 - weights.reshape(shape)) * filled[before] + weights.reshape(shape) * filled[after]
        else:
            filled[first : last + 1] = filled[known[0] if before < 0 else known[-1]]
        if inside and last - first + 1 <= max_gap:
            reliable[first : last + 1] = True
            interpolated += last - first + 1
    report = GapReport(frames, int(detected.sum()), interpolated, int((~reliable).sum()))
    return filled, reliable, report


def reliable_window(reliable: np.ndarray, start: int, end: int) -> bool:
    """Whether every frame of the inclusive window is reliable."""
    return bool(np.all(np.asarray(reliable, dtype=bool)[max(start, 0) : end + 1]))
