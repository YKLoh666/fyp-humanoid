"""Configuration dataclasses. Paths can be overridden with the ARCTIC_ROOT / MANO_DIR / WORK_DIR environment
variables or by CLI flags in scripts/.

pipeline_hash() covers everything that changes the *content* of a `.npz` — include
any new field that alters the stored arrays or the visibility mask (§5), otherwise
`is_done()` will skip a stale file after a config change.
"""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

from .utils import md5_short


@dataclass(frozen=True)
class Config:
    # --- paths ---
    data_root: Path = Path(
        os.environ.get("ARCTIC_ROOT", "third_party/arctic/data/arctic_data/data")
    )
    mano_dir: Path = Path(os.environ.get("MANO_DIR", "third_party/arctic/data/body_models"))
    work_dir: Path = Path(os.environ.get("WORK_DIR", "work"))
    protocol: str = "p2"  # egocentric protocol (reference only)

    # --- subject-level split (frozen in work/splits.json on first run) ---
    # ARCTIC hides s03 labels (official test), so s03 is absent locally.
    train_subjects: tuple = ("s01", "s02", "s04", "s06", "s08")
    val_subjects: tuple = ("s07",)
    test_subjects: tuple = ("s05", "s10")
    excluded_subjects: tuple = ("s03", "s09")

    # --- extraction pipeline (changing any of these invalidates finished sequences) ---
    hand_conf: float = 0.15
    ego_scale: float = 0.3  # ARCTIC crop_images.py: ego view only resized by 0.3
    wilor_rescale: float = 2.5  # WiLoR-mini ViTDetDataset bbox padding
    crop_alpha: float = 1.0  # crop-ray rotation strength (0 = off)
    extrinsics_mode: str = "w2c"  # verified against ARCTIC stored joints
    wilor_dtype: str = "float32"

    # --- §5 visibility mining (NEW; previously module-level and thus unused) ---
    view_type: str = "ego"  # "ego" | "exo"
    fps: int = 30  # ARCTIC native frame rate
    mine_mesh_occlusion: bool = True  # False = out-of-frame only (§5 degradation)
    obj_mesh_dir: str | None = None  # directory of articulated-object meshes

    # --- run control (not part of the pipeline hash) ---
    prefetch: int = 16
    bench_frames: int = 40
    cap_per_subject: int | None = 12
    max_seqs: int | None = None  # dry runs
    shard: tuple = (0, 1)  # (index, count)
    only_subjects: tuple | None = None
    force_rebuild: bool = False  # consumed by 01_build_dataset.py; kept for logging

    def __post_init__(self):
        if self.view_type != "ego" or self.fps != 30:
            raise ValueError("the retained extractor supports egocentric view 0 at 30 Hz")

    @property
    def seq_dir(self):
        return self.work_dir / "seqs"

    @property
    def det_dir(self):
        return self.work_dir / "dets"

    @property
    def model_dir(self):
        return self.work_dir / "models"

    @property
    def result_dir(self):
        return self.work_dir / "results"

    def pipeline_hash(self) -> str:
        key = [
            # extraction pipeline
            self.hand_conf,
            self.ego_scale,
            self.wilor_rescale,
            self.crop_alpha,
            self.extrinsics_mode,
            self.wilor_dtype,
            # §5 visibility mining — any of these changes the stored {s}_vis_mask
            self.view_type,
            self.fps,
            self.mine_mesh_occlusion,
            str(self.obj_mesh_dir) if self.obj_mesh_dir is not None else None,
        ]
        return md5_short(json.dumps(key))

    def replace(self, **kw) -> "Config":
        return replace(self, **kw)


@dataclass(frozen=True)
class RefinementConfig:
    receptive_field: int = 31
    supervised_length: int = 31
    train_stride: int = 5
    hidden: int = 128
    dropout: float = 0.1
    model: str = "mk_tcn"
    velocity_weight: float = 0.5
    acceleration_weight: float = 0.25
    bone_weight: float = 0.5
    lr: float = 0.001
    weight_decay: float = 0.0001
    batch: int = 64
    epochs: int = 100
    patience: int = 15
    seed: int = 42
    max_gap: int = 10
    common_radius: int = 7
    scale: float = 10.0
    min_detections: int = 50
    augmentation: bool = False
    occlusion_balanced: bool = False
    noise_mm: float = 0.0
    joint_mask_probability: float = 0.1
    gap_probability: float = 0.2
    use_mask: bool = True
    use_confidence: bool = True

    def __post_init__(self):
        if self.receptive_field not in (15, 31, 63):
            raise ValueError("receptive_field must be 15, 31 or 63")
        if (
            min(
                self.supervised_length,
                self.train_stride,
                self.hidden,
                self.batch,
                self.epochs,
                self.patience,
                self.max_gap,
                self.common_radius,
            )
            < 1
        ):
            raise ValueError("lengths and counts must be positive")
        if self.supervised_length < 3 or self.lr <= 0 or self.scale <= 0:
            raise ValueError("supervised_length >= 3 and positive learning rate/scale required")
        if self.model not in ("mk_tcn", "vanilla_tcn", "smoothnet"):
            raise ValueError("unknown refinement model")
        if self.common_radius > self.radius:
            raise ValueError("common_radius must fit the architectural context radius")
        if not all(0 <= p <= 1 for p in (self.joint_mask_probability, self.gap_probability)):
            raise ValueError("augmentation probabilities must be between zero and one")
        if not 0 <= self.dropout < 1 or self.noise_mm < 0:
            raise ValueError("invalid dropout or noise")
        if min(self.velocity_weight, self.acceleration_weight, self.bone_weight) < 0:
            raise ValueError("loss weights must be nonnegative")

    @property
    def radius(self):
        return self.receptive_field // 2

    @property
    def input_length(self):
        return self.supervised_length + self.receptive_field - 1
