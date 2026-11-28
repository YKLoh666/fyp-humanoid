import argparse
from pathlib import Path

from fyp_humanoid.build import run_all
from fyp_humanoid.config import Config
from fyp_humanoid.diagnostics import bias_by_subject, rebuild_index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path); ap.add_argument("--mano-dir", type=Path); ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--cap", type=int, default=12, help="max sequences per subject (stable, task-diverse picks); 0 = all")
    ap.add_argument("--shard", default="0/1", help="i/m: this process handles every m-th selected sequence")
    ap.add_argument("--subjects", nargs="*"); ap.add_argument("--dtype", default="float32")
    ap.add_argument("--dry-run", action="store_true", help="only the 3 highest-ranked sequences")
    ap.add_argument("--no-index", action="store_true", help="skip index.csv / bias table at the end")
    a = ap.parse_args()

    kw = dict(cap_per_subject=a.cap or None, shard=tuple(int(x) for x in a.shard.split("/")), wilor_dtype=a.dtype,
              max_seqs=3 if a.dry_run else None, only_subjects=tuple(a.subjects) if a.subjects else None)
    for k, v in (("data_root", a.data_root), ("mano_dir", a.mano_dir), ("work_dir", a.work_dir)):
        if v is not None:
            kw[k] = v
    cfg = Config(**kw)
    run_all(cfg)
    if not a.no_index and any(cfg.seq_dir.glob("s*/*.npz")):
        print(bias_by_subject(rebuild_index(cfg)))


if __name__ == "__main__":
    main()
