"""Configuration dataclasses. Paths can be overridden with the ARCTIC_ROOT / MANO_DIR / WORK_DIR environment
variables or by CLI flags in scripts/."""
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
    train_subjects: tuple = ("s01", "s02", "s04", "s06", "s07", "s08")
    val_subjects: tuple = ("s09",)
    test_subjects: tuple = ("s05", "s10")

    # --- extraction pipeline (changing any of these invalidates finished sequences) ---
    hand_conf: float = 0.15
    ego_scale: float = 0.3                            # ARCTIC crop_images.py: ego view only resized by 0.3
    wilor_rescale: float = 2.5                        # WiLoR-mini ViTDetDataset bbox padding
    crop_alpha: float = 1.0                           # crop-ray rotation strength (0 = off)
    extrinsics_mode: str = "w2c"                      # verified against ARCTIC stored joints
    wilor_dtype: str = "float32"

    # --- run control (not part of the pipeline hash) ---
    prefetch: int = 16
    bench_frames: int = 40
    cap_per_subject: Optional[int] = 12
    max_seqs: Optional[int] = None                    # dry runs
    shard: tuple = (0, 1)                             # (index, count)
    only_subjects: Optional[tuple] = None

    @property
    def seq_dir(self): return self.work_dir / "seqs"
    @property
    def det_dir(self): return self.work_dir / "dets"
    @property
    def model_dir(self): return self.work_dir / "models"
    @property
    def result_dir(self): return self.work_dir / "results"

    def pipeline_hash(self) -> str:
        key = [self.hand_conf, self.ego_scale, self.wilor_rescale, self.crop_alpha, self.extrinsics_mode, self.wilor_dtype]
        return md5_short(json.dumps(key))

    def replace(self, **kw) -> "Config":
        return replace(self, **kw)


@dataclass(frozen=True)
class TrainConfig:
    window: int = 64
    stride: int = 32                 # inference window stride (overlap-add)
    batch: int = 128                 # windows per step; the acceleration term is noisy, and at 32 the FC stayed frozen (docs/MODELS.md)
    steps: int = 2000
    lr: float = 1e-3
    weight_decay: float = 5e-2
    warmup: int = 200
    eval_every: int = 50
    patience: int = 16                # evaluations without improvement before stopping
    seed: int = 0
    res_l2: float = 0.0              # optional penalty on the residual size; off (at 1e-2 it was ~0.01% of the loss)
    acc_weight: float = 1.0          # loss = MPJPE + acc_weight * GT-relative acceleration error (see losses.py)
    gap_mode: str = "interp"         # 'interp': model sees the interpolated trajectory in gaps (output = interp + correction)
                                     # 'mask_token': gap frames are replaced by a learned token and the model predicts them directly
    max_depth: float = float("inf")   # depth gate (m) the data was loaded with (inf = off); stored so evaluation can warn on a mismatch
    synthetic: bool = False          # add synthetic gaps/outliers to the fine-tuning input; False = train and validate on the real
                                     # WiLoR detections as they are (pretraining always masks, GT has no gaps of its own)
    acc_ramp: float = 0.3            # fraction of fine-tuning steps over which the acceleration weight ramps up linearly from 0
    fc_norm: bool = True             # LayerNorm after each FC layer. Without it the default init shrinks the signal ~3x per layer and
                                     # the zero-init output layer sees almost-zero features (the FC then barely trains)
    pretrain_steps: int = 0          # >0: first learn gap-filling on masked ground truth for this many steps, then fine-tune
    # synthetic corruption applied to training windows
    gap_len: tuple = (1, 30)
    n_gaps: int = 1
    outlier_p: float = 0.2           # probability of injecting one 2-6 frame outlier run (5-15 cm)
    # model sizes
    d_model: int = 128
    layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    fc_hidden: int = 128

    def replace(self, **kw) -> "TrainConfig":
        return replace(self, **kw)