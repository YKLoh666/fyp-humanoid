"""The data protocol shared by tuning, training and evaluation (Methodology §2, §5), so the three scripts cannot drift apart.

  source 'gt'   targets are the clean GT; the inputs are the GT hidden where the §5 mined visibility masks say it is occluded
                (5-60 frame runs), plus synthetic gaps, Gaussian noise and single-frame spikes added per window (tc.synthetic = True)
  source 'det'  inputs are the real WiLoR detections (real gaps); `synthetic` adds the synthetic corruption on top
  canonical     left hands mirrored to the right-hand convention, every hand projected onto the train-set mean bone lengths
A Protocol is stored next to every tuned/trained model (best.json / train_meta.json) and read back by the evaluation.
"""
from dataclasses import asdict, dataclass

from .data import gt_pretrain_samples, load_samples, make_val_set


@dataclass(frozen=True)
class Protocol:
    source: str = "gt"          # 'gt' | 'det'
    canonical: bool = True
    mined: bool = True          # source gt: also hide the mined occlusion runs
    synthetic: bool = False     # source det: add synthetic corruption on top of the detections

    def tc(self, tc):
        """TrainConfig with the corruption switch this protocol needs."""
        return tc.replace(synthetic=True if self.source == "gt" else self.synthetic)

    def view(self, samples):
        """Samples as this protocol presents them to a model."""
        return gt_pretrain_samples(samples, mined=self.mined) if self.source == "gt" else samples

    def load(self, cfg, split):
        return self.view(load_samples(cfg.seq_dir, splits=(split,), canonical=self.canonical))

    def val_windows(self, cfg, tc):
        """Fixed val windows (seed 123, stride tc.stride): the early-stopping / tuning objective."""
        val = self.load(cfg, "val")
        if not val:
            raise SystemExit("no usable val samples (subject s07): check work/seqs and the frozen splits")
        w = make_val_set(val, tc.window, tc.stride, self.tc(tc))
        if float(w["ok"].sum()) == 0:
            raise SystemExit("val windows have no scored frames")
        return w

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        p = cls(**{k: d[k] for k in ("source", "canonical", "mined", "synthetic") if k in d})
        # old best.json files stored synthetic=True for source 'gt' (it always corrupts); normalise so equal protocols compare equal
        return cls(p.source, p.canonical, p.mined, p.synthetic if p.source == "det" else False)


def add_protocol_args(ap):
    ap.add_argument("--source", choices=("gt", "det"), default="gt")
    ap.add_argument("--no-mined", action="store_true", help="source gt: random gaps only, no mined occlusion masks")
    ap.add_argument("--no-canonical", action="store_true", help="skip left-hand mirroring and bone-length normalisation")
    ap.add_argument("--synthetic", action="store_true", help="source det: add synthetic corruption on top of the detections")
    ap.add_argument("--window", type=int, default=None, help="default: TrainConfig.window (128)")


def protocol_from_args(a):
    return Protocol(source=a.source, canonical=not a.no_canonical, mined=not a.no_mined,
                    synthetic=a.synthetic if a.source == "det" else False)


def train_config(a, tc):
    """Apply --window (stride = window // 2) to a TrainConfig."""
    return tc.replace(window=a.window, stride=max(1, a.window // 2)) if a.window else tc