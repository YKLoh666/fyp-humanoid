"""ARCTIC folder structure, sequence discovery, subject-level splits.

Layout used (relative to cfg.data_root):
  raw_seqs/sXX/<seq>.mano.npy            GT MANO (rot, pose, trans, shape per hand)
  raw_seqs/sXX/<seq>.egocam.dist.npy     ego intrinsics + per-frame extrinsics
  cropped_images/sXX/<seq>/0/*.jpg       ego view (view 0), 840x600
  splits_json/protocol_p{1,2}.json       official partition (reference only; test labels are hidden)
"""
import hashlib
import itertools
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

from ..utils import atomic_write_text


@dataclass(frozen=True)
class Seq:
    subject: str
    name: str
    mano_p: Path
    ego_p: Path
    img_dir: Path
    n_img: int
    split: str

    @property
    def key(self):
        return f"{self.subject}/{self.name}"


def discover_sequences(cfg):
    """-> (sequences with GT and ego images, list of (key, reason) for skipped ones)."""
    split_of = {**{s: "train" for s in cfg.train_subjects}, **{s: "val" for s in cfg.val_subjects},
                **{s: "test" for s in cfg.test_subjects}}
    seqs, problems = [], []
    for sdir in sorted((cfg.data_root / "raw_seqs").glob("s*")):
        if cfg.only_subjects and sdir.name not in cfg.only_subjects:
            continue
        for mano_p in tqdm(sorted(sdir.glob("*.mano.npy")), desc=f"scan {sdir.name}", leave=False):
            name = mano_p.name[: -len(".mano.npy")]
            key = f"{sdir.name}/{name}"
            ego_p = sdir / f"{name}.egocam.dist.npy"
            img_dir = cfg.data_root / "cropped_images" / sdir.name / name / "0"
            if not ego_p.exists():
                problems.append((key, "no egocam file")); continue
            if not img_dir.is_dir():
                problems.append((key, "no ego images")); continue
            n_img = sum(1 for e in os.scandir(img_dir) if e.name.endswith(".jpg"))
            if n_img == 0:
                problems.append((key, "empty image folder")); continue
            if sdir.name not in split_of:
                problems.append((key, "subject not assigned to a split")); continue
            seqs.append(Seq(sdir.name, name, mano_p, ego_p, img_dir, n_img, split_of[sdir.name]))
    return seqs, problems


def freeze_splits(cfg, seqs):
    """Write the split on first run; later runs must agree. Prevents silent test-set changes.
    Create it once (a dry run does) before launching parallel shards."""
    path = cfg.work_dir / "splits.json"
    cur = {q.key: q.split for q in seqs}
    if path.exists():
        old = json.loads(path.read_text())
        changed = [k for k in cur if k in old and old[k] != cur[k]]
        assert not changed, f"split changed for {changed[:5]}; delete {path} only if you accept re-doing the evaluation"
        cur = {**old, **cur}
        if cur == old:                       # nothing new: do not rewrite (every shard calls this at start-up)
            return
    atomic_write_text(path, json.dumps(cur, indent=1, sort_keys=True))


def describe_official_splits(cfg):
    """Print what ARCTIC ships (for mapping to the official p1/p2 partition)."""
    for p in sorted((cfg.data_root / "splits_json").glob("*.json")):
        obj = json.loads(p.read_text())
        if isinstance(obj, dict):
            print(p.name, {k: (len(v) if hasattr(v, "__len__") else v) for k, v in list(obj.items())[:8]})
        else:
            print(p.name, type(obj).__name__, len(obj))
    for p in sorted((cfg.data_root / "splits").glob("*.npy")):
        print(p.name, f"{p.stat().st_size / 1e9:.2f} GB")


def _task(name):
    """'microwave_use_01_retake' -> 'microwave_use'."""
    return re.sub(r"_\d+(_\w+)?$", "", name)


def pick_order(seqs):
    """Rank sequences within each subject: round-robin over (object, action) groups, hash-ordered.
    Any prefix is diverse, and a larger cap later keeps the earlier picks."""
    h = lambda s: hashlib.md5(s.encode()).hexdigest()
    rank = {}
    for subj in sorted({q.subject for q in seqs}):
        groups = {}
        for q in seqs:
            if q.subject == subj:
                groups.setdefault(_task(q.name), []).append(q)
        lists = [sorted(g, key=lambda q: h(q.key)) for _, g in sorted(groups.items(), key=lambda kv: h(kv[0]))]
        r = 0
        for tier in itertools.zip_longest(*lists):
            for q in tier:
                if q is not None:
                    rank[q.key] = r
                    r += 1
    return rank


def select_sequences(cfg, seqs):
    """Cap per subject (diverse, stable), dry-run limit, then shard. Same cap/max_seqs must be used by all shards."""
    rank = pick_order(seqs)
    if cfg.cap_per_subject:
        seqs = [q for q in seqs if rank[q.key] < cfg.cap_per_subject]
    seqs = sorted(seqs, key=lambda q: (rank[q.key], q.subject))     # all subjects fill in together
    if cfg.max_seqs:
        seqs = seqs[: cfg.max_seqs]
    i, m = cfg.shard
    assert 0 <= i < m, f"bad shard {cfg.shard}"
    return [q for j, q in enumerate(seqs) if j % m == i]