"""
common.py
=========
Shared utilities used by predict.py, interpolate.py, smooth.py, draw.py.

JSON SCHEMA (track-based, one entry per frame index, null = not detected)
---------------------------------------------------------------------------
{
  "fps": 25.0,
  "width": 1280,
  "height": 720,
  "num_frames": 200,
  "tracks": {
    "left":  [null, [[x,y], ...x21...], null, ...],   # length == num_frames
    "right": [[[x,y], ...x21...], null, ...]
  },
  "interpolated": {                         # only present after interpolate.py
    "left":  [false, true, false, ...],     # true = this frame was filled in
    "right": [...]
  }
}

ASSUMPTION: at most one left hand + one right hand per frame (single person,
bimanual scenario). If WiLoR-mini detects two hands of the same handedness
in one frame (false positive), we keep the first one and drop the rest --
fine for a single-person demo, but flag this if you later record footage
with a second person in view.
"""

import json

import numpy as np

# Standard 21-point hand skeleton connectivity (wrist=0, then 4 joints per finger)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
]

HAND_COLORS = {
    "right": (0, 255, 255),  # yellow, BGR
    "left": (255, 0, 255),   # magenta, BGR
}
INTERPOLATED_COLOR = (128, 128, 128)  # grey, used to flag filled-in frames


# ---------------------------------------------------------------------
# JSON I/O
# ---------------------------------------------------------------------
def save_track_json(path, fps, width, height, tracks, interpolated=None):
    """tracks: dict like {'left': [...], 'right': [...]}, each entry either
    None or a (21, 2) list-of-lists of pixel coordinates."""
    num_frames = len(next(iter(tracks.values())))
    payload = {
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "tracks": tracks,
    }
    if interpolated is not None:
        payload["interpolated"] = interpolated
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def load_track_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------
# Track <-> numpy helpers
# ---------------------------------------------------------------------
def track_to_array(track):
    """Convert a track (list of None | (21,2) list) into:
    - values: (num_frames, 21, 2) float array, NaN where missing
    - valid_mask: (num_frames,) bool array, True where a real detection exists
    NaN (not zero) is used for missing so smoothing/interpolation code can't
    silently mistake a gap for a real coordinate at the origin.
    """
    num_frames = len(track)
    values = np.full((num_frames, 21, 2), np.nan, dtype=np.float64)
    valid_mask = np.zeros(num_frames, dtype=bool)
    for i, entry in enumerate(track):
        if entry is not None:
            values[i] = np.array(entry, dtype=np.float64)
            valid_mask[i] = True
    return values, valid_mask


def array_to_track(values, valid_mask):
    """Inverse of track_to_array. Frames where valid_mask is False become
    None; all other frames (including interpolated ones) are exported as
    plain lists, regardless of whether NaNs remain (caller's responsibility
    to have filled them if valid_mask says True)."""
    track = []
    for i in range(len(values)):
        if valid_mask[i]:
            track.append(values[i].tolist())
        else:
            track.append(None)
    return track


# ---------------------------------------------------------------------
# Video I/O
# ---------------------------------------------------------------------
def open_video_reader(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, fps, width, height


class FFmpegVideoWriter:
    """Pipes raw BGR frames into a real ffmpeg process to produce a
    properly encoded, widely-compatible H.264 mp4 -- avoids the
    unreliable/limited-compatibility output of cv2.VideoWriter's built-in
    mp4v encoder. Requires the `ffmpeg` binary on PATH.
    """

    def __init__(self, output_path, fps, width, height):
        import subprocess
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_bgr):
        self.proc.stdin.write(frame_bgr.tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()