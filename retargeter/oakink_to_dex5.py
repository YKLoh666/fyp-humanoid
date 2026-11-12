from __future__ import annotations

import argparse
import importlib
import inspect
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

# ---------------------------------------------------------------------
# Import your existing retargeting implementation
# ---------------------------------------------------------------------
#
try:
    from retargeter.dex5_retargeting import (
        Dex5Retargeter,
        extract_human_hand_state_from_mano_vertices,
    )
    from simulation.mujoco_dex5_qref_test import (
        apply_q_ref,
        launch_viewer,
        load_dex5_model,
    )
except ModuleNotFoundError:
    # Also support running this file from inside the retargeter directory.
    from dex5_retargeting import (
        Dex5Retargeter,
        extract_human_hand_state_from_mano_vertices,
    )
    from simulation.mujoco_dex5_qref_test import (
        apply_q_ref,
        launch_viewer,
        load_dex5_model,
    )


# ---------------------------------------------------------------------
# OakInk / MANO utilities
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class OakInkManoFrame:
    index: int
    pose_axis_angle: np.ndarray
    shape: np.ndarray
    translation: np.ndarray

def load_oakink_hand_param(path: str | Path) -> dict:
    """
    Load an OakInk hand_param.pkl.

    Supports:
        - pickle.load()
        - torch.load() fallback

    Returns:
        Dictionary containing MANO parameters.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"OakInk file does not exist: {path}")

    # First try normal pickle.
    try:
        with path.open("rb") as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            return data

    except Exception:
        pass

    # Fallback to torch serialization.
    try:
        data = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if isinstance(data, dict):
            return data

    except Exception as exc:
        raise RuntimeError(
            f"Could not load OakInk file: {path}\n"
            f"Last error: {exc}"
        ) from exc

    raise ValueError(
        f"OakInk file did not contain a dictionary: {path}"
    )


def print_dict_structure(data: dict, indent: int = 0) -> None:
    """
    Print OakInk dictionary structure.

    Useful if your particular OakInk release uses slightly
    different key names.
    """
    prefix = " " * indent

    for key, value in data.items():

        if isinstance(value, dict):
            print(f"{prefix}{key}: <dict>")
            print_dict_structure(value, indent + 2)

        elif isinstance(value, np.ndarray):
            print(
                f"{prefix}{key}: "
                f"numpy shape={value.shape}, dtype={value.dtype}"
            )

        elif torch.is_tensor(value):
            print(
                f"{prefix}{key}: "
                f"torch shape={tuple(value.shape)}, dtype={value.dtype}"
            )

        else:
            print(
                f"{prefix}{key}: "
                f"{type(value).__name__} = {value}"
            )


def find_key_recursive(
    data: dict,
    possible_names: tuple[str, ...],
):
    """
    Recursively search a dictionary for one of the requested keys.
    """

    # Exact match first.
    for name in possible_names:
        if name in data:
            return data[name]

    # Recursive search.
    for value in data.values():
        if isinstance(value, dict):
            result = find_key_recursive(value, possible_names)

            if result is not None:
                return result

    return None


def to_numpy(value) -> np.ndarray:
    """
    Convert torch / numpy / list values to numpy.
    """

    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def _pose_frames(
    pose: np.ndarray,
    *,
    pose_format: str,
    quat_order: str,
) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape == (48,):
        detected_format = "axis-angle"
        frames = pose.reshape(1, 48)
    elif pose.shape == (16, 3):
        detected_format = "axis-angle"
        frames = pose.reshape(1, 48)
    elif pose.shape == (64,):
        detected_format = "quaternion"
        frames = pose.reshape(1, 16, 4)
    elif pose.shape == (16, 4):
        detected_format = "quaternion"
        frames = pose.reshape(1, 16, 4)
    elif pose.ndim == 2 and pose.shape[1] == 48:
        detected_format = "axis-angle"
        frames = pose.reshape(-1, 48)
    elif pose.ndim == 2 and pose.shape[1] == 64:
        detected_format = "quaternion"
        frames = pose.reshape(-1, 16, 4)
    elif pose.ndim == 3 and pose.shape[1:] == (16, 3):
        detected_format = "axis-angle"
        frames = pose.reshape(-1, 48)
    elif pose.ndim == 3 and pose.shape[1:] == (16, 4):
        detected_format = "quaternion"
        frames = pose
    else:
        raise ValueError(
            "Expected MANO pose shape (48,), (16,3), (64,), (16,4), "
            f"(T,48), (T,16,3), (T,64), or (T,16,4); got {pose.shape}"
        )

    if pose_format != "auto" and pose_format != detected_format:
        values_per_frame = int(np.prod(frames.shape[1:]))
        raise ValueError(
            f"MANO pose has {values_per_frame} values per frame, which is "
            f"{detected_format} data, but pose_format={pose_format!r}. "
            "A quaternion MANO frame requires 64 values (16 x 4)."
        )
    if detected_format == "axis-angle":
        return frames.astype(np.float32)
    return np.stack(
        [oakink_pose_to_axis_angle(frame, quat_order=quat_order) for frame in frames]
    ).astype(np.float32)


def _broadcast_mano_parameter(
    value,
    *,
    name: str,
    width: int,
    frame_count: int,
) -> np.ndarray:
    array = np.asarray(to_numpy(value), dtype=np.float32)
    array = np.squeeze(array)
    if array.shape == (width,):
        return np.repeat(array[None, :], frame_count, axis=0)
    if array.ndim == 2 and array.shape[1] == width:
        if array.shape[0] == 1:
            return np.repeat(array, frame_count, axis=0)
        if array.shape[0] == frame_count:
            return array.astype(np.float32)
    raise ValueError(
        f"Expected {name} shape ({width},), (1,{width}), or "
        f"({frame_count},{width}); got {array.shape}"
    )


def extract_oakink_mano_frames(
    data: dict,
    *,
    pose_format: str = "auto",
    quat_order: str = "wxyz",
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> list[OakInkManoFrame]:
    if pose_format not in {"auto", "axis-angle", "quaternion"}:
        raise ValueError("pose_format must be 'auto', 'axis-angle', or 'quaternion'")
    if quat_order not in {"wxyz", "xyzw"}:
        raise ValueError("quat_order must be 'wxyz' or 'xyzw'")
    if frame_stride <= 0:
        raise ValueError("frame_stride must be positive")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")

    pose = find_key_recursive(data, ("pose", "mano_pose", "hand_pose"))
    shape = find_key_recursive(data, ("shape", "betas", "mano_shape"))
    translation = find_key_recursive(data, ("tsl", "trans", "translation", "transl"))
    if pose is None:
        raise KeyError("Could not find MANO pose in OakInk data")
    if shape is None:
        raise KeyError("Could not find MANO shape/betas in OakInk data")
    if translation is None:
        raise KeyError("Could not find MANO translation in OakInk data")

    poses = _pose_frames(to_numpy(pose), pose_format=pose_format, quat_order=quat_order)
    shapes = _broadcast_mano_parameter(shape, name="MANO shape", width=10, frame_count=len(poses))
    translations = _broadcast_mano_parameter(
        translation,
        name="MANO translation",
        width=3,
        frame_count=len(poses),
    )
    if not all(np.all(np.isfinite(value)) for value in (poses, shapes, translations)):
        raise ValueError("OakInk MANO parameters must contain only finite values")

    selected_indices = list(range(0, len(poses), frame_stride))
    if max_frames is not None:
        selected_indices = selected_indices[:max_frames]
    return [
        OakInkManoFrame(
            index=index,
            pose_axis_angle=poses[index].copy(),
            shape=shapes[index].copy(),
            translation=translations[index].copy(),
        )
        for index in selected_indices
    ]


# ---------------------------------------------------------------------
# MANO model loading
# ---------------------------------------------------------------------

def load_mano_model(
    mano_root: str | Path,
    side: str = "right",
    *,
    flat_hand_mean: bool = True,
):
    """
    Load MANO using smplx, with manopth as a fallback.

    flat_hand_mean must match the convention the pose parameters were
    fitted with. OakInk poses are relative to the flat hand
    (manotorch default, flat_hand_mean=True). Loading them with
    flat_hand_mean=False adds the MANO mean pose on top and closes the
    hand into a fist.

    Expected MANO model directory structure is typically something like:

        mano_root/
            MANO_RIGHT.pkl
            MANO_LEFT.pkl

    Install:

        pip install smplx

    If you use a different MANO library, replace this function with
    your MANO loader.
    """

    mano_root = Path(mano_root)

    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec

    numpy_aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for alias, value in numpy_aliases.items():
        if alias not in np.__dict__:
            setattr(np, alias, value)

    if side.lower() not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'")

    try:
        import smplx
    except ImportError:
        smplx = None

    if smplx is not None:
        smplx_model_root = mano_root
        if (mano_root / "MANO_RIGHT.pkl").is_file() or (mano_root / "MANO_LEFT.pkl").is_file():
            smplx_loader = smplx.MANO
        else:
            smplx_loader = smplx.create

        try:
            if smplx_loader is smplx.MANO:
                mano = smplx.MANO(
                    model_path=str(smplx_model_root),
                    use_pca=False,
                    flat_hand_mean=flat_hand_mean,
                    is_rhand=side.lower() == "right",
                    batch_size=1,
                )
            else:
                mano = smplx.create(
                    model_path=str(smplx_model_root),
                    model_type="mano",
                    use_pca=False,
                    flat_hand_mean=flat_hand_mean,
                    is_rhand=side.lower() == "right",
                    batch_size=1,
                )
        except Exception as exc:
            raise RuntimeError(
                f"smplx is installed, but could not load MANO from {smplx_model_root}.\n"
                "Expected one of these layouts:\n"
                "  <mano-root>\\mano\\MANO_RIGHT.pkl and MANO_LEFT.pkl\n"
                "  <mano-root>\\MANO_RIGHT.pkl and MANO_LEFT.pkl\n"
                f"Original smplx error: {exc}"
            ) from exc
        return mano, "smplx"

    try:
        from manopth.manolayer import ManoLayer
    except ImportError as exc:
        raise ImportError(
            "A MANO backend is required for this script. "
            "Install the Python-3.13-compatible backend with:\n"
            "    python -m pip install smplx\n"
            "The MANO model folder must contain MANO_RIGHT.pkl/MANO_LEFT.pkl."
        ) from exc

    mano = ManoLayer(
        mano_root=str(mano_root),
        use_pca=False,
        ncomps=45,
        flat_hand_mean=flat_hand_mean,
        side=side.lower(),
    )
    return mano, "manopth"


# ---------------------------------------------------------------------
# MANO pose conversion
# ---------------------------------------------------------------------

def oakink_pose_to_axis_angle(
    pose: np.ndarray,
    *,
    quat_order: str = "wxyz",
) -> np.ndarray:
    """
    Convert OakInk MANO quaternion pose to MANO axis-angle pose.

    OakInk documentation describes pose as:

        16 x 4

    quaternion rotations.

    We convert:

        (16, 4)
            ↓
        (16, 3)
            ↓
        (48,)

    The 48-value representation is already axis-angle. Quaternion input
    requires 64 values and may use WXYZ or XYZW ordering.
    """

    pose = np.asarray(pose, dtype=np.float32)

    if quat_order not in {"wxyz", "xyzw"}:
        raise ValueError("quat_order must be 'wxyz' or 'xyzw'")

    if pose.shape == (48,) or pose.size == 48:
        return pose.reshape(16, 3).astype(np.float32)

    if pose.shape == (16, 3):
        return pose.astype(np.float32)

    if pose.shape == (16, 4):
        quats = pose.copy()

    elif pose.size == 64:
        quats = pose.reshape(16, 4)

    else:
        raise ValueError(
            f"Expected OakInk pose shape (48,), (16,3), or (16,4), got {pose.shape}"
        )

    # Normalize quaternion.
    norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = quats / np.clip(norm, 1e-8, None)

    if quat_order == "xyzw":
        quats = quats[:, [3, 0, 1, 2]]

    # Convert normalized [w, x, y, z].
    w = quats[:, 0]
    x = quats[:, 1]
    y = quats[:, 2]
    z = quats[:, 3]

    # Quaternion -> axis angle.
    angle = 2.0 * np.arccos(
        np.clip(w, -1.0, 1.0)
    )

    sin_half = np.sqrt(
        np.maximum(1.0 - w * w, 0.0)
    )

    axis = np.zeros((16, 3), dtype=np.float32)

    valid = sin_half > 1e-7

    axis[valid, 0] = x[valid] / sin_half[valid]
    axis[valid, 1] = y[valid] / sin_half[valid]
    axis[valid, 2] = z[valid] / sin_half[valid]

    # Near-zero rotation:
    # axis direction doesn't matter, so use x-axis.
    axis[~valid, 0] = 1.0

    axis_angle = axis * angle[:, None]

    return axis_angle.astype(np.float32)


# ---------------------------------------------------------------------
# MANO forward
# ---------------------------------------------------------------------

def generate_mano_vertices(
    mano,
    mano_backend: str,
    pose: np.ndarray,
    shape: np.ndarray,
    translation: np.ndarray,
    *,
    use_global_orient: bool = True,
) -> np.ndarray:
    """
    Run MANO forward pass.

    Returns:

        vertices: (778, 3)
    """

    pose = np.asarray(pose, dtype=np.float32)
    shape = np.asarray(shape, dtype=np.float32)
    translation = np.asarray(translation, dtype=np.float32)

    # ---------------------------------------------------------------
    # Pose
    # ---------------------------------------------------------------

    pose_axis_angle = oakink_pose_to_axis_angle(pose)
    if not use_global_orient:
        # pose_axis_angle has shape (16, 3): row 0 is the wrist rotation.
        pose_axis_angle = pose_axis_angle.copy()
        pose_axis_angle[0] = 0.0

    # manopth expects:
    #
    # pose:
    #   [batch, 48]
    #
    # shape:
    #   [batch, 10]
    #
    pose_tensor = torch.from_numpy(
        pose_axis_angle
    ).reshape(1, 48)

    shape_tensor = torch.from_numpy(
        shape
    ).reshape(1, 10)

    # ---------------------------------------------------------------
    # Forward MANO
    # ---------------------------------------------------------------

    with torch.no_grad():
        if mano_backend == "smplx":
            output = mano(
                betas=shape_tensor,
                global_orient=pose_tensor[:, :3],
                hand_pose=pose_tensor[:, 3:],
            )
            vertices = output.vertices
            wrist = output.joints[:, 0]
        else:
            output = mano(
                th_pose_coeffs=pose_tensor,
                th_betas=shape_tensor,
            )
            # manopth returns millimetres.
            vertices = output[0] / 1000.0
            wrist = output[1][:, 0] / 1000.0

    # OakInk stores tsl as the wrist position (manotorch center_idx=0):
    # the mesh is centred on the wrist joint before tsl is added.
    vertices = (vertices - wrist[:, None, :])[0].detach().cpu().numpy()

    if vertices.shape != (778, 3):
        raise ValueError(
            f"Expected MANO vertices (778,3), "
            f"got {vertices.shape}"
        )

    # ---------------------------------------------------------------
    # Apply OakInk translation.
    # ---------------------------------------------------------------

    if translation.shape != (3,):
        translation = translation.reshape(3)

    vertices = vertices + translation[None, :]

    return vertices.astype(np.float32)


# ---------------------------------------------------------------------
# OBJ writer
# ---------------------------------------------------------------------

def save_vertices_as_obj(
    vertices: np.ndarray,
    path: str | Path,
) -> None:
    """
    Save MANO vertices as a simple OBJ.

    This writes vertices only.

    Your existing load_mano_obj_vertices() only needs the v lines,
    so faces are not required.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    vertices = np.asarray(vertices)

    with path.open("w", encoding="utf-8") as f:

        f.write("# MANO vertices generated from OakInk\n")

        for vertex in vertices:
            f.write(
                f"v {vertex[0]:.8f} "
                f"{vertex[1]:.8f} "
                f"{vertex[2]:.8f}\n"
            )


# ---------------------------------------------------------------------
# Debugging
# ---------------------------------------------------------------------

def print_mano_parameters(
    pose: np.ndarray,
    shape: np.ndarray,
    translation: np.ndarray,
) -> None:

    print()
    print("=" * 70)
    print("MANO PARAMETERS")
    print("=" * 70)

    print("pose shape       :", pose.shape)
    print("shape shape      :", shape.shape)
    print("translation      :", translation.shape)

    print()
    print("translation:")
    print(
        np.array2string(
            translation,
            precision=6,
            separator=", ",
        )
    )

    print()
    print("shape:")
    print(
        np.array2string(
            shape,
            precision=6,
            separator=", ",
        )
    )

    print()
    print("pose:")
    print(
        np.array2string(
            pose,
            precision=6,
            separator=", ",
        )
    )


# ---------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Convert an OakInk MANO grasp into Dex5 joint commands."
        )
    )

    parser.add_argument(
        "--oakink-hand",
        type=Path,
        required=True,
        help="Path to OakInk hand_param.pkl",
    )

    parser.add_argument(
        "--mano-root",
        type=Path,
        required=True,
        help=(
            "Directory containing MANO_RIGHT.pkl / MANO_LEFT.pkl"
        ),
    )

    parser.add_argument(
        "--urdf",
        type=Path,
        default=None,
        help="Dex5 URDF path. Defaults to the Dex5 URDF matching --side.",
    )

    parser.add_argument(
        "--side",
        choices=("right", "left"),
        default="right",
        help="MANO hand side",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=250,
        help="Number of retargeting optimization steps",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.04,
        help="Retargeting learning rate",
    )

    parser.add_argument(
        "--smooth-weight",
        type=float,
        default=1e-3,
        help="Retargeting smoothness weight",
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help=(
            "Optional MANO-to-Dex5 scale. "
            "If omitted, automatic scale is used."
        ),
    )

    parser.add_argument(
        "--output-obj",
        type=Path,
        default=Path(
            "output/oakink_mano_grasp.obj"
        ),
        help="Output MANO vertex OBJ",
    )

    parser.add_argument(
        "--show-keys",
        action="store_true",
        help="Print the OakInk dictionary structure and exit.",
    )

    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Apply q_ref to Dex5 and open the interactive MuJoCo viewer.",
    )

    parser.add_argument(
        "--simplified",
        action="store_true",
        help="Replace robot meshes with spheres for MuJoCo debugging.",
    )

    parser.add_argument(
        "--animate",
        action="store_true",
        help="Animate open hand to retargeted grasp in the MuJoCo viewer.",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Viewer animation FPS when --animate is used.",
    )

    args = parser.parse_args()

    if args.urdf is None:
        side_letter = "R" if args.side == "right" else "L"
        args.urdf = Path(
            f"assets/robots/Dex5-1P/{side_letter}/Dex5-URDF-{side_letter}.urdf"
        )

    # ---------------------------------------------------------------
    # 1. Load OakInk
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("1. Loading OakInk grasp")
    print("=" * 70)

    oakink = load_oakink_hand_param(
        args.oakink_hand
    )

    print("OakInk file:", args.oakink_hand)

    if args.show_keys:
        print()
        print_dict_structure(oakink)
        return

    # ---------------------------------------------------------------
    # 2. Extract MANO parameters
    # ---------------------------------------------------------------

    pose = find_key_recursive(
        oakink,
        (
            "pose",
            "mano_pose",
            "hand_pose",
        ),
    )

    shape = find_key_recursive(
        oakink,
        (
            "shape",
            "betas",
            "mano_shape",
        ),
    )

    translation = find_key_recursive(
        oakink,
        (
            "tsl",
            "trans",
            "translation",
            "transl",
        ),
    )

    if pose is None:
        raise KeyError(
            "Could not find MANO pose in OakInk file."
        )

    if shape is None:
        raise KeyError(
            "Could not find MANO shape/betas in OakInk file."
        )

    if translation is None:
        raise KeyError(
            "Could not find MANO translation (tsl) in OakInk file."
        )

    pose = to_numpy(pose).astype(np.float32)
    shape = to_numpy(shape).astype(np.float32)
    translation = to_numpy(translation).astype(np.float32)

    # Remove unnecessary dimensions.
    pose = np.squeeze(pose)
    shape = np.squeeze(shape)
    translation = np.squeeze(translation)

    print_mano_parameters(
        pose,
        shape,
        translation,
    )

    # ---------------------------------------------------------------
    # 3. Load MANO
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("2. Loading MANO")
    print("=" * 70)

    mano, mano_backend = load_mano_model(
        args.mano_root,
        side=args.side,
    )

    print("MANO side:", args.side)

    # ---------------------------------------------------------------
    # 4. Generate 778 MANO vertices
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("3. Generating MANO mesh")
    print("=" * 70)

    vertices = generate_mano_vertices(
        mano=mano,
        mano_backend=mano_backend,
        pose=pose,
        shape=shape,
        translation=translation,
    )

    print("MANO vertices:", vertices.shape)

    # ---------------------------------------------------------------
    # 5. Save MANO OBJ
    # ---------------------------------------------------------------

    save_vertices_as_obj(
        vertices,
        args.output_obj,
    )

    print("Saved MANO OBJ:")
    print(" ", args.output_obj)

    # ---------------------------------------------------------------
    # 6. Extract palm + fingertips
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("4. Extracting human hand state")
    print("=" * 70)

    human_state = (
        extract_human_hand_state_from_mano_vertices(
            vertices
        )
    )

    print("Palm:")
    print(
        np.array2string(
            human_state.palm_pose[:3, 3],
            precision=6,
            separator=", ",
        )
    )

    print()
    print("Fingertips:")

    for finger in (
        "thumb",
        "index",
        "middle",
        "ring",
        "little",
    ):
        print(
            f"  {finger:7s}:",
            np.array2string(
                human_state.fingertips[finger],
                precision=6,
                separator=", ",
            ),
        )

    # ---------------------------------------------------------------
    # 7. Dex5 retargeting
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("5. Retargeting MANO -> Dex5")
    print("=" * 70)

    retargeter = Dex5Retargeter(
        args.urdf,
        scale=args.scale,
    )

    result = retargeter.retarget(
        human_state,
        steps=args.steps,
        lr=args.lr,
        smooth_weight=args.smooth_weight,
    )

    # ---------------------------------------------------------------
    # 8. Print Dex5 result
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("DEX5 RESULT")
    print("=" * 70)

    print()
    print("Command joints:")

    for index, name in enumerate(
        retargeter.kinematics.command_joint_names
    ):
        print(
            f"  {index:2d}: "
            f"{name:30s} "
            f"{result.q_ref[index]: .6f} rad"
        )

    print()
    print("q_ref:")
    print(
        np.array2string(
            result.q_ref,
            precision=6,
            separator=", ",
        )
    )

    print()
    print("full_qpos:")
    print(
        np.array2string(
            result.full_qpos,
            precision=6,
            separator=", ",
        )
    )

    print()
    print("Retargeting loss:")
    print(f"  {result.loss:.10f}")

    print()
    print("Human-to-Dex5 scale:")
    print(f"  {result.scale:.4f}")
    print("Palm alignment RMSE:")
    print(f"  {result.alignment_rmse * 1000.0:.2f} mm")
    print("Dex5 base pose in the MANO/world frame:")
    print(
        np.array2string(
            result.robot_base_pose,
            precision=5,
            separator=", ",
        )
    )

    # ---------------------------------------------------------------
    # 9. Compare fingertips
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("FINGERTIP ERROR")
    print("=" * 70)

    for finger in (
        "thumb",
        "index",
        "middle",
        "ring",
        "little",
    ):

        target = result.target_fingertips[finger]
        robot = result.robot_fingertips[finger]

        error = np.linalg.norm(
            robot - target
        )

        print(
            f"{finger:7s}: "
            f"{error:.6f} m"
        )

    if args.viewer:
        print()
        print("=" * 70)
        print("6. Showing q_ref in MuJoCo")
        print("=" * 70)

        kinematics, model, loaded_urdf = load_dex5_model(
            args.urdf,
            simplify_geometry=args.simplified,
        )
        try:
            data = mujoco.MjData(model)
            full_qpos = apply_q_ref(
                model,
                data,
                kinematics,
                result.q_ref,
            )
            print("Applied q_ref to MuJoCo.")
            print(
                "MuJoCo full_qpos:",
                np.array2string(
                    full_qpos,
                    precision=6,
                    separator=", ",
                ),
            )
            if args.animate:
                mujoco_viewer = importlib.import_module("mujoco.viewer")

                frame_delay = 1.0 / max(args.fps, 1e-6)
                phase = np.linspace(0.0, 1.0, 45, dtype=np.float32)
                alphas = np.concatenate([phase, phase[::-1]])
                with mujoco_viewer.launch_passive(model, data) as viewer:
                    frame_index = 0
                    while viewer.is_running():
                        alpha = float(alphas[frame_index % len(alphas)])
                        animated_q_ref = result.q_ref * alpha
                        apply_q_ref(
                            model,
                            data,
                            kinematics,
                            animated_q_ref,
                        )
                        viewer.sync()
                        frame_index += 1
                        time.sleep(frame_delay)
            else:
                launch_viewer(model, data)
        finally:
            if hasattr(loaded_urdf, "cleanup"):
                loaded_urdf.cleanup()
            else:
                loaded_urdf.unlink(missing_ok=True)

    print()
    print("Done.")


if __name__ == "__main__":
    main()