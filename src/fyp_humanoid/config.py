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
from typing import Optional

from .utils import md5_short


@dataclass(frozen=True)
class Config:
    # --- paths ---
    data_root: Path = Path(os.environ.get("ARCTIC_ROOT", "third_party/arctic/data/arctic_data/data"))
    mano_dir: Path = Path(os.environ.get("MANO_DIR", "third_party/arctic/data/body_models"))
    work_dir: Path = Path(os.environ.get("WORK_DIR", "work"))
    protocol: str = "p2"                              # egocentric protocol (reference only)

    # --- subject-level split (frozen in work/splits.json on first run) ---
    # ARCTIC hides s03 labels (official test), so s03 is absent locally.
    train_subjects: tuple = ("s01", "s02", "s04", "s06", "s08")
    val_subjects:   tuple = ("s07",)
    test_subjects:  tuple = ("s05", "s10")
    excluded_subjects: tuple = ("s03", "s09")

    # --- extraction pipeline (changing any of these invalidates finished sequences) ---
    hand_conf: float = 0.15
    ego_scale: float = 0.3                            # ARCTIC crop_images.py: ego view only resized by 0.3
    wilor_rescale: float = 2.5                        # WiLoR-mini ViTDetDataset bbox padding
    crop_alpha: float = 1.0                           # crop-ray rotation strength (0 = off)
    extrinsics_mode: str = "w2c"                      # verified against ARCTIC stored joints
    wilor_dtype: str = "float32"

    # --- §5 visibility mining (NEW; previously module-level and thus unused) ---
    view_type: str = "ego"                            # "ego" | "exo"
    fps: int = 30                                     # ARCTIC native frame rate
    mine_mesh_occlusion: bool = True                  # False = out-of-frame only (§5 degradation)
    obj_mesh_dir: Optional[str] = None                # directory of articulated-object meshes

    # --- run control (not part of the pipeline hash) ---
    prefetch: int = 16
    bench_frames: int = 40
    cap_per_subject: Optional[int] = 12
    max_seqs: Optional[int] = None                    # dry runs
    shard: tuple = (0, 1)                             # (index, count)
    only_subjects: Optional[tuple] = None
    force_rebuild: bool = False                       # consumed by 01_build_dataset.py; kept for logging

    @property
    def seq_dir(self): return self.work_dir / "seqs"
    @property
    def det_dir(self): return self.work_dir / "dets"
    @property
    def model_dir(self): return self.work_dir / "models"
    @property
    def result_dir(self): return self.work_dir / "results"

    def pipeline_hash(self) -> str:
        key = [
            # extraction pipeline
            self.hand_conf, self.ego_scale, self.wilor_rescale, self.crop_alpha,
            self.extrinsics_mode, self.wilor_dtype,
            # §5 visibility mining — any of these changes the stored {s}_vis_mask
            self.view_type, self.fps, self.mine_mesh_occlusion,
            str(self.obj_mesh_dir) if self.obj_mesh_dir is not None else None,
        ]
        return md5_short(json.dumps(key))

    def replace(self, **kw) -> "Config":
        return replace(self, **kw)


@dataclass(frozen=True)
class TrainConfig:
    window: int = 128                # §5: T = 128 frames at 30 Hz
    stride: int = 64                  # inference window stride (overlap-add)
    batch: int = 128
    steps: int = 2000
    lr: float = 1e-3
    weight_decay: float = 5e-2
    warmup: int = 200
    eval_every: int = 50
    patience: int = 16
    seed: int = 0
    res_l2: float = 0.0
    acc_weight: float = 1.0
    gap_mode: str = "interp"
    max_depth: float = float("inf")   # depth gate (m) the data was loaded with (inf = off)
    synthetic: bool = False
    acc_ramp: float = 0.3
    fc_norm: bool = True
    pretrain_steps: int = 0
    # synthetic corruption (§5.2)
    gap_len: tuple = (5, 60)         # §5: contiguous occlusions of 5-60 frames (also the range of mined runs that are used)
    n_gaps: int = 2                  # §5.1 says up to 60-frame gaps, ~2 windows per clip
    outlier_p: float = 0.2
    outlier_len: tuple = (1, 1)      # §5: isolated single-frame spikes
    noise_mm: tuple = (2.0, 12.0)    # §5.2 Gaussian depth/triangulation noise range
    # model sizes
    d_model: int = 128
    layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    fc_hidden: int = 128

    def replace(self, **kw) -> "TrainConfig":
        return replace(self, **kw)