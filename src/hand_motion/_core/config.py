"""Configuration dataclasses. Paths can be overridden with the ARCTIC_ROOT / MANO_DIR / WORK_DIR environment
variables or by CLI flags in scripts/.

pipeline_hash() covers everything that changes the *content* of a `.npz` — include
any new field that alters the stored arrays or the visibility mask, otherwise
`is_done()` will skip a stale file after a config change.
"""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

from hand_motion._core.utils import md5_short


@dataclass(frozen=True)
class Config:
    # --- paths ---
    data_root: Path = Path(
        os.environ.get("ARCTIC_ROOT", "third_party/arctic/data/arctic_data/data")
    )
    mano_dir: Path = Path(os.environ.get("MANO_DIR", "third_party/arctic/data/body_models"))
    work_dir: Path = Path(os.environ.get("WORK_DIR", "work"))
    protocol: str = "p2"  # ARCTIC egocentric protocol

    # --- local study split derived from P2, with s06 held out for evaluation ---
    # s03's ground truth is withheld, so it has no local paired recordings.
    train_subjects: tuple = ("s01", "s02", "s04", "s07", "s08", "s09", "s10")
    val_subjects: tuple = ("s05",)
    test_subjects: tuple = ("s06",)
    excluded_subjects: tuple = ("s03",)

    # --- extraction pipeline (changing any of these invalidates finished sequences) ---
    hand_conf: float = 0.15
    ego_scale: float = 0.3  # ARCTIC crop_images.py: ego view only resized by 0.3
    wilor_rescale: float = 2.5  # WiLoR-mini ViTDetDataset bbox padding
    crop_alpha: float = 1.0  # crop-ray rotation strength (0 = off)
    extrinsics_mode: str = "w2c"  # verified against ARCTIC stored joints
    wilor_dtype: str = "float32"

    # --- optional external-occlusion annotation ---
    view_type: str = "ego"  # "ego" | "exo"
    fps: int = 30  # ARCTIC native frame rate
    mine_mesh_occlusion: bool = True  # False = out-of-frame labels only
    obj_mesh_dir: str | None = None  # directory of articulated-object meshes

    # --- run control (not part of the pipeline hash) ---
    prefetch: int = 16
    bench_frames: int = 40
    cap_per_subject: int | None = 12
    max_seqs: int | None = None  # dry runs
    shard: tuple = (0, 1)  # (index, count)
    only_subjects: tuple | None = None
    cache_only: bool = False  # reuse existing predictions; never invoke WiLoR
    force_rebuild: bool = False  # replace compatible pairs in the selected build

    def __post_init__(self):
        if self.view_type != "ego" or self.fps != 30:
            raise ValueError("the retained extractor supports egocentric view 0 at 30 Hz")

    @property
    def seq_dir(self):
        return self.work_dir / "seqs"

    @property
    def det_dir(self):
        return self.work_dir / "dets"

    def pipeline_hash(self) -> str:
        key = [
            # extraction pipeline
            self.hand_conf,
            self.ego_scale,
            self.wilor_rescale,
            self.crop_alpha,
            self.extrinsics_mode,
            self.wilor_dtype,
            # Visibility mining — any of these changes the stored {s}_vis_mask
            self.view_type,
            self.fps,
            self.mine_mesh_occlusion,
            str(self.obj_mesh_dir) if self.obj_mesh_dir is not None else None,
        ]
        return md5_short(json.dumps(key))

    def replace(self, **kw) -> "Config":
        return replace(self, **kw)


@dataclass(frozen=True)
class MotionConfig:
    fps: int = 30
    max_gap: int = 10
    min_detections: int = 50
    pose_smooth: float = 10.0
    wrist_xy_smooth: float = 10.0
    wrist_depth_smooth: float = 50.0
    rotation_delta: float = 0.15
    wrist_delta: float = 0.03
    iterations: int = 4
    window: int = 9
    polyorder: int = 2
    min_cutoff: float = 1.0
    beta: float = 5.0
    seed: int = 42
    accuracy_tolerance: float = 0.10
    bone_tolerance_mm: float = 0.5

    def __post_init__(self):
        if self.fps != 30 or min(self.max_gap, self.min_detections, self.iterations) < 1:
            raise ValueError("positive counts and 30 Hz required")
        if min(self.pose_smooth, self.wrist_xy_smooth, self.wrist_depth_smooth, self.beta) < 0:
            raise ValueError("smoothing parameters must be nonnegative")
        if min(self.rotation_delta, self.wrist_delta, self.min_cutoff) <= 0:
            raise ValueError("robust scales and cutoff must be positive")
        if self.window < 3 or self.window % 2 == 0 or not 0 <= self.polyorder < self.window:
            raise ValueError("odd window >=3 and polynomial order below window required")
        if self.accuracy_tolerance < 0 or self.bone_tolerance_mm < 0:
            raise ValueError("fidelity tolerances must be nonnegative")


@dataclass(frozen=True)
class NeuralConfig:
    objective: str = "orientation"
    hidden: int = 64
    supervised: int = 31
    stride: int = 5
    batch: int = 32
    epochs: int = 100
    patience: int = 15
    lr: float = 0.0003
    weight_decay: float = 0.0001
    seed: int = 42
    rotation_limit: float = 0.2
    ray_limit: float = 0.02
    log_depth_limit: float = 0.05
    correction_weight: float = 0.02 / 17
    wrist_speed_tolerance: float = 0.05

    def __post_init__(self):
        if self.objective not in ("orientation", "wrist"):
            raise ValueError("objective must be orientation or wrist")
        if self.correction_weight < 0 or self.wrist_speed_tolerance < 0:
            raise ValueError("correction weight and wrist speed tolerance must be nonnegative")
        if (
            min(self.hidden, self.supervised, self.stride, self.batch, self.epochs, self.patience)
            < 1
        ):
            raise ValueError("positive neural dimensions/budgets required")
        if (
            self.supervised < 3
            or min(self.lr, self.rotation_limit, self.ray_limit, self.log_depth_limit) <= 0
        ):
            raise ValueError(
                "positive learning rate/correction bounds and supervised length >=3 required"
            )
