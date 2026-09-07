"""
smooth.py -- Unit 4: temporal smoothing
=========================================
Loads a track JSON and applies temporal smoothing to reduce frame-to-frame
jitter -- the "shaky hand" symptom of per-frame-only reconstruction models
like WiLoR (no built-in temporal reasoning).

IMPORTANT: smoothing is a SEQUENTIAL, stateful operation -- it needs an
unbroken run of frames to filter across. If your input JSON still has
missing (null) frames, this script will refuse to smooth across the gap
silently; instead it smooths each contiguous valid run separately and
warns you. For best results, run interpolate.py FIRST so there are no
gaps left to worry about, then smooth the result:

    predict.py -> interpolate.py -> smooth.py

USAGE
-----
    python smooth.py --input interpolated.json --output smoothed.json --method oneeuro
    python smooth.py --input interpolated.json --output smoothed.json --method savgol --window 7 --polyorder 2

--method oneeuro (default): One-Euro Filter (Casiez et al. 2012), no extra
    dependency beyond numpy. Good general-purpose choice, adapts to speed
    (less smoothing during fast motion, more during slow/still moments).
--method savgol: Savitzky-Golay filter (needs `pip install scipy`).
    Simpler, purely local polynomial smoothing -- good baseline to compare
    against oneeuro.
"""

import argparse

import numpy as np

from common import load_track_json, save_track_json, track_to_array, array_to_track

from scipy.signal import savgol_filter


class   OneEuroFilter:
    """Minimal One-Euro Filter for a single scalar signal over time.
    Reference: Casiez, Roussel, Vogel (2012), "1€ Filter: A Simple Speed-based
    Low-pass Filter for Noisy Input in Interactive Systems."
    """

    def __init__(self, freq, mincutoff=1.0, beta=0.0, dcutoff=1.0):
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x_prev = None
        self.dx_prev = 0.0

    def _alpha(self, cutoff):
        te = 1.0 / self.freq
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x):
        if self.x_prev is None:
            self.x_prev = x
            return x
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.dcutoff)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.mincutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


def smooth_run_oneeuro(values_run, fps, mincutoff, beta):
    """values_run: (T, 21, 2) contiguous, no NaNs. Returns smoothed copy."""
    T = values_run.shape[0]
    out = np.zeros_like(values_run)
    # One independent filter per (joint, coordinate) -- 21 * 2 = 42 filters
    filters = [[OneEuroFilter(fps, mincutoff, beta) for _ in range(2)] for _ in range(21)]
    for t in range(T):
        for j in range(21):
            for c in range(2):
                out[t, j, c] = filters[j][c].filter(values_run[t, j, c])
    return out


def smooth_run_savgol(values_run, window, polyorder):
    T = values_run.shape[0]
    win = min(window, T if T % 2 == 1 else T - 1)  # savgol needs odd window <= length
    if win < polyorder + 2:
        return values_run.copy()  # run too short to smooth meaningfully, leave as-is
    out = np.zeros_like(values_run)
    for j in range(21):
        for c in range(2):
            out[:, j, c] = savgol_filter(values_run[:, j, c], win, polyorder, mode="interp")
    return out


def find_contiguous_valid_runs(valid_mask):
    """Yield (start, end) index pairs (end exclusive) of contiguous True runs."""
    T = len(valid_mask)
    t = 0
    while t < T:
        if not valid_mask[t]:
            t += 1
            continue
        start = t
        while t < T and valid_mask[t]:
            t += 1
        yield start, t


def smooth_track(values, valid_mask, fps, method, **kwargs):
    new_values = values.copy()
    n_gap_frames_skipped = 0

    runs = list(find_contiguous_valid_runs(valid_mask))
    if len(runs) > 1:
        n_gap_frames_skipped = int((~valid_mask).sum())
        print(f"  WARNING: {n_gap_frames_skipped} missing frames remain -- "
              f"smoothing {len(runs)} separate contiguous run(s) independently. "
              f"Run interpolate.py first to avoid this.")

    for start, end in runs:
        run = values[start:end]
        if method == "oneeuro":
            smoothed = smooth_run_oneeuro(run, fps, kwargs["mincutoff"], kwargs["beta"])
        elif method == "savgol":
            smoothed = smooth_run_savgol(run, kwargs["window"], kwargs["polyorder"])
        else:
            raise ValueError(f"Unknown method: {method}")
        new_values[start:end] = smoothed

    return new_values


def smooth_file(input_path, output_path, method, mincutoff, beta, window, polyorder):
    data = load_track_json(input_path)
    tracks = data["tracks"]
    fps = data["fps"]

    new_tracks = {}
    for hand in ("left", "right"):
        values, valid_mask = track_to_array(tracks[hand])
        if valid_mask.sum() == 0:
            new_tracks[hand] = tracks[hand]
            continue
        print(f"{hand}: smoothing with method={method}")
        smoothed_values = smooth_track(
            values, valid_mask, fps, method,
            mincutoff=mincutoff, beta=beta, window=window, polyorder=polyorder,
        )
        new_tracks[hand] = array_to_track(smoothed_values, valid_mask)

    # carry over interpolated flags unchanged, if present, for draw.py
    interpolated = data.get("interpolated")
    save_track_json(
        output_path, fps, data["width"], data["height"],
        tracks=new_tracks, interpolated=interpolated,
    )
    print(f"Done -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to input track JSON")
    parser.add_argument("--output", required=True, help="Path to write smoothed JSON")
    parser.add_argument("--method", default="oneeuro", choices=["oneeuro", "savgol"])
    # One-Euro params
    parser.add_argument("--mincutoff", type=float, default=1.0,
                         help="One-Euro: lower = smoother but more lag")
    parser.add_argument("--beta", type=float, default=0.0,
                         help="One-Euro: higher = less lag during fast motion")
    # Savitzky-Golay params
    parser.add_argument("--window", type=int, default=7, help="Savgol: window length (odd)")
    parser.add_argument("--polyorder", type=int, default=2, help="Savgol: polynomial order")
    args = parser.parse_args()

    smooth_file(args.input, args.output, args.method,
                args.mincutoff, args.beta, args.window, args.polyorder)