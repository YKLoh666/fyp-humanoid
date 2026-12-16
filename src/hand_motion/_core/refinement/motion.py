"""Offline stabilization of WiLoR shape, rotations and camera-space wrist motion."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from hand_motion._core.config import Config
from hand_motion._core.constants import ARCTIC_TO_OPENPOSE, TIP_VERTEX_IDS
from hand_motion._core.data import interpolate, supported
from hand_motion._core.utils import runs

METHODS = (
    "orientation_refined",
    "wrist_refined",
    "refined",
    "raw",
    "linear",
    "savgol",
    "one_euro",
    "shape",
    "articulation",
    "structured_init",
    "const_rot_control",
)
METHOD_ALIASES = {"stabilized": "structured_init", "calibrated": "const_rot_control"}


def robust_smooth(values, weights, strength, delta, iterations):
    """IRLS: weighted data fidelity + second differences (per-frame units)."""
    n = len(values)
    if n < 3 or strength == 0:
        return values.copy()
    shape = values.shape
    y = values.reshape(n, -1)
    result = y.copy()
    difference = sparse.diags(
        [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)],
        [0, 1, 2],
        shape=(n - 2, n),
        format="csc",
    )
    penalty = strength * (difference.T @ difference)
    for _ in range(iterations):
        residual = np.sqrt(np.mean((result - y) ** 2, axis=1))
        robust = 1 / np.sqrt(1 + (residual / delta) ** 2)
        w = weights * robust
        # Gap variables have no data fidelity. A tiny ridge prevents singular degeneracies.
        result = spsolve(sparse.diags(w + 1e-10, format="csc") + penalty, w[:, None] * y)
        result = np.asarray(result).reshape(n, -1)
    return result.reshape(shape)


def project_rotations(matrix):
    u, _, v = np.linalg.svd(matrix)
    correction = np.broadcast_to(np.eye(3), matrix.shape).copy()
    correction[..., -1, -1] = np.linalg.det(u @ v)
    return u @ correction @ v


def interpolate_rotations(matrices, available):
    result = np.broadcast_to(np.eye(3), matrices.shape).copy()
    anchors = np.flatnonzero(available)
    if not len(anchors):
        return result
    times = np.arange(len(matrices)).clip(anchors[0], anchors[-1])
    for j in range(matrices.shape[1]):
        if len(anchors) == 1:
            result[:, j] = matrices[anchors[0], j]
        else:
            result[:, j] = Slerp(anchors, Rotation.from_matrix(matrices[anchors, j]))(
                times
            ).as_matrix()
    return result


def weighted_median(values, weights):
    result = []
    for column in values.T:
        order = np.argsort(column)
        index = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
        result.append(column[order[min(index, len(order) - 1)]])
    return np.asarray(result)


@lru_cache(maxsize=2)
def mano_layer(path):
    import smplx

    return smplx.MANOLayer(str(path), use_pca=False).eval()


def decode(rotations, betas, crop, side, mano_path=None):
    """Canonical-right parameters -> original-handedness camera-relative joints."""
    import torch

    path = mano_path or Config().mano_dir / "mano/MANO_RIGHT.pkl"
    layer = mano_layer(str(path))
    result = []
    with torch.no_grad():
        for a in range(0, len(rotations), 128):
            b = min(a + 128, len(rotations))
            r = torch.as_tensor(rotations[a:b], dtype=torch.float32)
            output = layer(
                global_orient=r[:, :1],
                hand_pose=r[:, 1:],
                betas=torch.tensor(betas[a:b], dtype=torch.float32),
            )
            joints = torch.cat(
                (output.joints[:, :16], output.vertices[:, TIP_VERTEX_IDS]), 1
            ).numpy()[:, ARCTIC_TO_OPENPOSE]
            joints -= joints[:, :1].copy()
            if side == 0:
                joints[..., 0] *= -1
            result.append(np.einsum("tjc,tdc->tjd", joints, crop[a:b]))
    return np.concatenate(result)


def euro(values, fps, cutoff, beta):
    output = values.copy()
    derivative = np.zeros_like(values[0])

    def alpha(c):
        return 1 / (1 + fps / (2 * np.pi * c))

    for t in range(1, len(values)):
        velocity = (values[t] - output[t - 1]) * fps
        derivative = alpha(1.0) * velocity + (1 - alpha(1.0)) * derivative
        a = alpha(cutoff + beta * np.abs(derivative))
        output[t] = a * values[t] + (1 - a) * output[t - 1]
    return output


def refine(recording, side, config, method="structured_init", checkpoint=None):
    method = METHOD_ALIASES.get(method, method)
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    if method in ("orientation_refined", "wrist_refined", "refined"):
        from hand_motion._core.refinement.pipeline import predict_pipeline

        return predict_pipeline(recording, side, config, method, checkpoint)
    if method == "const_rot_control":
        if checkpoint is None:
            raise ValueError("const_rot_control requires a training-fitted rotation file")
        saved = json.loads(Path(checkpoint).read_text())
        matrix = np.asarray(saved["rotations_row_vectors"][side])
        if (
            matrix.shape != (3, 3)
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix), 1)
        ):
            raise ValueError("calibration must be a proper rotation")
        result = refine(recording, side, config, "structured_init")
        joints = result["joints"]
        result["joints"] = (joints - joints[:, :1]) @ matrix + joints[:, :1]
        if result["rotations"] is not None:
            mirror = np.diag([-1, 1, 1]) if side == 0 else np.eye(3)
            result["rotations"][:, 0] = mirror @ matrix.T @ mirror @ result["rotations"][:, 0]
            result["wrist_rotation"] = matrix.T @ result["wrist_rotation"]
        return result
    raw = recording.raw[:, side]
    available = np.isfinite(raw).all((1, 2)) & (raw[:, 0, 2] > 0)
    valid = supported(available, config.max_gap)
    if method == "raw":
        valid = available.copy()
    result = {
        "joints": np.full_like(raw, np.nan, dtype=float),
        "valid": valid,
        "available": available,
        "reconstructed": valid & ~available,
        "rotations": None,
        "betas": None,
    }
    if not available.any():
        return result
    confidence = np.clip(np.nan_to_num(recording.confidence[:, side], nan=0.0), 0.05, 1.0)
    initialized = interpolate(raw, available)
    if method in ("raw", "linear", "savgol", "one_euro"):
        result["joints"] = initialized
        for a, b in runs(valid):
            if method == "savgol":
                length = min(config.window, b - a if (b - a) % 2 else b - a - 1)
                if length > config.polyorder:
                    result["joints"][a:b] = savgol_filter(
                        initialized[a:b], length, config.polyorder, axis=0
                    )
            elif method == "one_euro":
                result["joints"][a:b] = euro(
                    initialized[a:b], config.fps, config.min_cutoff, config.beta
                )
        if method in ("savgol", "one_euro"):
            result["joints"] = interpolate(result["joints"], available)
        result["joints"][~valid] = np.nan
        return result
    if recording.pose is None or recording.betas is None or recording.crop_rotations is None:
        raise ValueError("stabilization requires cached WiLoR MANO parameters and crop rotations")
    parameter_valid = np.isfinite(recording.pose[:, side]).all((1, 2)) & np.isfinite(
        recording.betas[:, side]
    ).all(-1)
    if not parameter_valid[available].all():
        raise ValueError("WiLoR MANO parameters are missing for detected frames")
    rotations = np.broadcast_to(np.eye(3), (len(raw), 16, 3, 3)).copy()
    rotations[available] = (
        Rotation.from_rotvec(recording.pose[available, side].reshape(-1, 3))
        .as_matrix()
        .reshape(-1, 16, 3, 3)
    )
    # Validate coordinate conventions before substituting the parametric representation.
    original = decode(
        rotations[available],
        recording.betas[available, side],
        recording.crop_rotations[available, side],
        side,
    )
    discrepancy = np.max(np.abs(original - (raw[available] - raw[available, :1])))
    if discrepancy > 5e-4:
        raise ValueError(f"WiLoR/MANO round-trip mismatch: {discrepancy * 1000:.3f} mm")
    fixed_shape = weighted_median(recording.betas[available, side], confidence[available])
    betas = np.broadcast_to(fixed_shape, (len(raw), 10)).copy()
    crop = recording.crop_rotations[:, side]
    # Stabilize camera-aligned global orientation, not the crop orientation alone.
    mirror = np.diag([-1, 1, 1]) if side == 0 else np.eye(3)
    rotations[available, 0] = crop[available] @ mirror @ rotations[available, 0] @ mirror
    rotations = interpolate_rotations(rotations, available)
    wrist = initialized[:, 0].copy()
    for a, b in runs(valid):
        weights = confidence[a:b] * available[a:b]
        if method in ("articulation", "structured_init"):
            for j in range(16):
                rotations[a:b, j] = project_rotations(
                    robust_smooth(
                        rotations[a:b, j],
                        weights,
                        config.pose_smooth,
                        config.rotation_delta,
                        config.iterations,
                    )
                )
        if method == "structured_init":
            representation = np.column_stack(
                (wrist[a:b, :2] / wrist[a:b, 2:3], np.log(wrist[a:b, 2]))
            )
            representation[:, :2] = robust_smooth(
                representation[:, :2],
                weights,
                config.wrist_xy_smooth,
                config.wrist_delta,
                config.iterations,
            )
            representation[:, 2:3] = robust_smooth(
                representation[:, 2:3],
                weights,
                config.wrist_depth_smooth,
                config.wrist_delta,
                config.iterations,
            )
            z = np.exp(np.clip(representation[:, 2], -10, 10))
            wrist[a:b] = np.column_stack((representation[:, :2] * z[:, None], z))
    # Missing outputs use interpolation of the detected poses only.
    rotations = interpolate_rotations(rotations, available)
    wrist = interpolate(wrist, available)
    # Camera-aligned global rotation -> canonical MANO root. Crop correction is already included.
    canonical = rotations.copy()
    canonical[:, 0] = mirror @ rotations[:, 0] @ mirror
    local = decode(canonical, betas, np.broadcast_to(np.eye(3), (len(raw), 3, 3)), side)
    result.update(
        joints=local + wrist[:, None],
        rotations=canonical,
        wrist_rotation=rotations[:, 0],
        betas=betas,
    )
    result["joints"][~valid] = np.nan
    return result
