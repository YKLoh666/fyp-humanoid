"""Checkerboard calibration and portable pinhole camera profiles for the demo."""

from datetime import datetime, timezone

import cv2
import numpy as np

MIN_VIEWS = 12
MAX_VIEWS = 40


def checkerboard_svg(columns=9, rows=6, square_mm=25.):
    """Columns/rows count interior corners; the printed board has one extra square."""
    width, height = (columns + 1) * square_mm + 20, (rows + 1) * square_mm + 20
    squares = []
    for y in range(rows + 1):
        for x in range(columns + 1):
            if (x + y) % 2 == 0:
                squares.append(f'<rect x="{10 + x * square_mm}" y="{10 + y * square_mm}" '
                               f'width="{square_mm}" height="{square_mm}" fill="black"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" '
            f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>'
            + "".join(squares) + '</svg>')


def detect_board(image, columns=9, rows=6):
    """Return subpixel corners and an annotated RGB thumbnail, or actionable feedback."""
    if image is None or image.ndim != 3 or min(image.shape[:2]) < 100:
        raise ValueError("The camera image could not be read at a usable resolution")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(
        gray, (columns, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        raise ValueError("Board not found. Show the entire board, improve lighting and hold it still.")
    corners = corners.astype(np.float32)
    coverage = cv2.contourArea(cv2.convexHull(corners)) / (gray.shape[0] * gray.shape[1])
    if coverage < .025:
        raise ValueError("The board is too small in the picture. Move it closer.")
    preview = image.copy()
    cv2.drawChessboardCorners(preview, (columns, rows), corners, True)
    preview = cv2.resize(preview, (360, round(360 * gray.shape[0] / gray.shape[1])))
    return corners, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)


def is_duplicate(corners, previous, image_size):
    """Reject near-identical views, allowing reversed checkerboard corner ordering."""
    scale = np.asarray(image_size)
    current = np.asarray(corners).reshape(-1, 2) / scale
    for old in previous:
        old = np.asarray(old).reshape(-1, 2) / scale
        distance = min(np.linalg.norm(current - old, axis=1).mean(),
                       np.linalg.norm(current - old[::-1], axis=1).mean())
        if distance < .025:
            return True
    return False


def calibrate_camera(corners, image_size, columns=9, rows=6, square_mm=25., name="My camera"):
    """Fit a five-coefficient pinhole model (k3 fixed) with basic conditioning checks.

    Quality thresholds are demonstration heuristics, not guarantees of metric accuracy.
    Reprojection RMS uses both image coordinates per point, as OpenCV does.
    """
    if not MIN_VIEWS <= len(corners) <= MAX_VIEWS:
        raise ValueError(f"Collect {MIN_VIEWS}–{MAX_VIEWS} different board views first")
    width, height = image_size
    if min(width, height, square_mm) <= 0 or min(columns, rows) < 3:
        raise ValueError("Image dimensions, board dimensions and square size must be positive")
    points = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in corners]
    if any(p.shape != (columns * rows, 1, 2) or not np.isfinite(p).all() for p in points):
        raise ValueError("Each view must contain every interior checkerboard corner")
    centres = np.stack([p.mean((0, 1)) for p in points]) / [width, height]
    if np.any(np.ptp(centres, axis=0) < .15):
        raise ValueError("Move the board around more. Include left, right, upper and lower views.")
    board = np.zeros((columns * rows, 3), np.float32)
    board[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * (square_mm / 1000)
    rms, k, distortion, rotations, translations = cv2.calibrateCamera(
        [board] * len(points), points, (width, height), None, None, flags=cv2.CALIB_FIX_K3)
    if (not np.isfinite(rms) or not np.isfinite(k).all() or not np.isfinite(distortion).all()
            or not .15 * max(image_size) < min(k[0, 0], k[1, 1])
            or max(k[0, 0], k[1, 1]) > 5 * max(image_size)
            or not 0 < k[0, 2] < width or not 0 < k[1, 2] < height):
        raise ValueError("Unstable calibration. Collect more varied tilted views and try again.")
    normals = np.stack([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
    tilt_spread = float(np.degrees(np.arccos(np.clip(normals @ normals.T, -1, 1))).max())
    if tilt_spread < 15:
        raise ValueError("Tilt the board more. Flat views alone do not constrain focal length well.")
    errors = []
    for observed, rotation, translation in zip(points, rotations, translations):
        projected = cv2.projectPoints(board, rotation, translation, k, distortion)[0]
        errors.append(float(np.sqrt(np.mean(np.sum((observed - projected) ** 2, axis=2)))))
    if rms > 3:
        raise ValueError("Calibration error exceeds 3 pixels. Recapture sharp, well-lit views.")
    return {
        "schema_version": 1, "name": name.strip() or "My camera", "model": "opencv_pinhole",
        "created_at": datetime.now(timezone.utc).isoformat(), "image_size": [width, height],
        "K": k.tolist(), "distortion": distortion.reshape(-1).tolist(),
        "board": {"inner_columns": columns, "inner_rows": rows, "square_mm": square_mm},
        "calibration": {
            "views": len(points), "rms_pixels": float(rms), "per_view_rms_pixels": errors,
            "tilt_spread_degrees": tilt_spread,
            "status": "review" if rms > 1 else "usable",
            "note": "Reprojection fit and view-diversity checks do not guarantee 3D accuracy",
        },
    }


def profile_for_video(profile, video_size):
    """Map a profile to an upright video with the same aspect ratio and optical framing."""
    if not isinstance(profile, dict):
        raise TypeError("Camera profile must be a JSON object containing K")
    k = np.asarray(profile["K"], float)
    size = np.asarray(profile.get("image_size", video_size), float)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Camera profile image_size must contain positive width and height")
    if not np.isclose(size[0] / size[1], video_size[0] / video_size[1], rtol=.01):
        raise ValueError("Camera profile aspect ratio differs from the video. Use matching camera settings.")
    if k.shape != (3, 3):
        raise ValueError("Camera profile K must be a 3 x 3 matrix")
    distortion = np.asarray(profile.get("distortion", [0.] * 5), float).reshape(-1)
    if len(distortion) not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
        raise ValueError("Invalid OpenCV pinhole distortion coefficients")
    if profile.get("model", "opencv_pinhole") != "opencv_pinhole":
        raise ValueError("Only OpenCV pinhole profiles are supported; fisheye needs a separate model")
    return np.diag([video_size[0] / size[0], video_size[1] / size[1], 1.]) @ k, distortion
