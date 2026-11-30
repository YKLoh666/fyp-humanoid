"""Build the ARCTIC-ego .npz dataset (schema v3).

Modes (default = auto-shard):
  (default)     auto-shard into N parallel worker subprocesses
                N = min(8, cpu_count // 2); children receive `--shard i/N`
  --shards N    override worker count (1 = single process)
  --shard i/m   manual single-shard (used internally by --shards)
  --dry-run     read-only report; ignores --shards
  --smoke N     run only N sequences end-to-end
  --force       rebuild .npz (leaves .pkl caches intact)
  --purge-dets  delete .pkl caches (forces re-inference; hours of GPU)

Progress:
  Parent prints a `shards` progress bar (one tick per finished shard).
  Per-sequence detail in work/logs/shard{i}_of{N}.log:
      tail -f work/logs/shard*_of*.log
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from tqdm.auto import tqdm

from fyp_humanoid.build import run_all
from fyp_humanoid.config import Config
from fyp_humanoid.diagnostics import bias_by_subject, rebuild_index
from fyp_humanoid.arctic.discovery import discover_sequences, freeze_splits


# --------------------------------------------------------------------- helpers
def _auto_shards() -> int:
    return min(8, max(1, (os.cpu_count() or 2) // 2))


def _try_unlink(p: Path) -> bool:
    try:
        p.unlink()
        return True
    except OSError:
        return False


def _build_cfg(a, **overrides) -> Config:
    kw = dict(
        cap_per_subject=a.cap or None,
        max_seqs=a.smoke or None,
        wilor_dtype=a.dtype,
        only_subjects=tuple(a.subjects) if a.subjects else None,
        view_type=a.view_type,
        fps=a.fps,
        mine_mesh_occlusion=(not a.no_mesh_occlusion),
        obj_mesh_dir=str(a.obj_mesh_dir) if a.obj_mesh_dir is not None else None,
    )
    for k, v in (("data_root", a.data_root),
                 ("mano_dir", a.mano_dir),
                 ("work_dir", a.work_dir)):
        if v is not None:
            kw[k] = v
    kw.update(overrides)
    return Config(**kw)

# --------------------------------------------------------------------- sharding
def _shard_child_cmd(a, i: int, m: int) -> list[str]:
    """Rebuild the same CLI for one shard; parent's --force/--purge-dets
    already ran, index is rebuilt once by the parent."""
    cmd = [sys.executable, "-m", "scripts.01_build_dataset"]
    if a.data_root:         cmd += ["--data-root", str(a.data_root)]
    if a.mano_dir:          cmd += ["--mano-dir", str(a.mano_dir)]
    if a.work_dir:          cmd += ["--work-dir", str(a.work_dir)]
    if a.obj_mesh_dir:      cmd += ["--obj-mesh-dir", str(a.obj_mesh_dir)]
    if a.subjects:          cmd += ["--subjects", *a.subjects]
    if a.no_mesh_occlusion: cmd += ["--no-mesh-occlusion"]
    if a.view_type != "ego": cmd += ["--view-type", a.view_type]
    if a.fps != 30:         cmd += ["--fps", str(a.fps)]
    if a.smoke:             cmd += ["--smoke", str(a.smoke)]
    cmd += ["--cap", str(a.cap)]
    cmd += ["--dtype", a.dtype]
    cmd += ["--shard", f"{i}/{m}"]
    cmd += ["--no-index"]
    return cmd


def _preflight_freeze_splits(cfg: Config) -> None:
    """Freeze splits ONCE, before any child can race on splits.json."""
    if (cfg.work_dir / "splits.json").exists():
        return
    seqs, _ = discover_sequences(cfg)
    if seqs:
        freeze_splits(cfg, seqs)


def _run_sharded(a, n_shards: int) -> list:
    cfg_pre = _build_cfg(a, max_seqs=None)          # discovery sees ALL seqs
    cfg_pre.work_dir.mkdir(parents=True, exist_ok=True)
    log_dir = cfg_pre.work_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    _preflight_freeze_splits(cfg_pre)

    if a.purge_dets:
        n = sum(1 for p in cfg_pre.det_dir.glob("s*/*.pkl") if _try_unlink(p))
        if n: print(f"[purge-dets] removed {n} .pkl files")
    if a.force:
        n = sum(1 for p in cfg_pre.seq_dir.glob("s*/*.npz") if _try_unlink(p))
        if n: print(f"[force] removed {n} .npz files")

    print(f"[parent] launching {n_shards} shards, logs under {log_dir}/")
    procs = []
    for i in range(n_shards):
        log_path = log_dir / f"shard{i}_of{n_shards}.log"
        fh = open(log_path, "w")
        cmd = _shard_child_cmd(a, i, n_shards)
        p  = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        procs.append((i, p, log_path, fh))
        print(f"[parent] shard {i}/{n_shards}  pid={p.pid}  log={log_path}")

    completed, t0 = set(), time.perf_counter()
    try:
        with tqdm(total=n_shards, desc="shards", unit="shard", smoothing=0) as bar:
            while len(completed) < n_shards:
                for i, p, _, _ in procs:
                    if i not in completed and p.poll() is not None:
                        completed.add(i)
                        bar.update(1)
                time.sleep(1)
    except KeyboardInterrupt:
        print("\n[parent] Ctrl+C — terminating children …")
        for _, p, _, _ in procs: p.terminate()
        for _, p, _, _ in procs:
            try: p.wait(timeout=15)
            except subprocess.TimeoutExpired: p.kill()
        raise
    finally:
        for _, _, _, fh in procs: fh.close()

    elapsed = time.perf_counter() - t0
    fails = [(i, p.returncode, lp) for i, p, lp, _ in procs if p.returncode != 0]
    if fails:
        print(f"\n[parent] {len(fails)} shard(s) failed after {elapsed:.0f}s:")
        for i, rc, lp in fails:
            print(f"  shard {i}: rc={rc}  log={lp}")
    else:
        print(f"\n[parent] all {n_shards} shards completed in {elapsed:.0f}s")
    return fails


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ---- data locations
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--mano-dir", type=Path)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--obj-mesh-dir", type=Path,
                    help="ARCTIC meta/object_vtemplates directory for §5 mesh-raycast occlusion")

    # ---- selection
    ap.add_argument("--cap", type=int, default=12)
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--dtype", default="float32")

    # ---- sharding
    ap.add_argument("--shard", default=None,
                    help="i/m: this process handles every m-th selected sequence "
                         "(manual single-shard; used internally by --shards)")
    ap.add_argument("--shards", type=int, default=None, metavar="N",
                    help=f"auto-shard into N parallel workers "
                         f"(default: {_auto_shards()} from this machine; --shards 1 = single process)")

    # ---- modes
    ap.add_argument("--dry-run", action="store_true",
                    help="read-only report; ignores --shards")
    ap.add_argument("--smoke", type=int, default=0, metavar="N",
                    help="run only N sequences end-to-end")

    # ---- action flags
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--purge-dets", action="store_true")

    # ---- mining
    ap.add_argument("--view-type", default="ego", choices=("ego", "exo"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-mesh-occlusion", action="store_true")

    # ---- post-processing
    ap.add_argument("--no-index", action="store_true")

    a = ap.parse_args()

    if a.shard is not None and a.shards is not None:
        raise SystemExit("--shard and --shards are mutually exclusive")

    # ---- manual single-shard (child path)
    if a.shard is not None:
        i, m = (int(x) for x in a.shard.split("/"))
        if not (0 <= i < m):
            raise SystemExit(f"bad --shard {a.shard}: need 0 <= i < m")
        cfg = _build_cfg(a, shard=(i, m))
        run_all(cfg)
        if not a.no_index and any(cfg.seq_dir.glob("s*/*.npz")):
            print(bias_by_subject(rebuild_index(cfg)))
        return

    # ---- auto / explicit sharding
    n_shards = _auto_shards() if a.shards is None else max(1, a.shards)
    if n_shards > 1:
        fails = _run_sharded(a, n_shards)
        if not a.no_index and not fails:
            cfg = _build_cfg(a)
            if any(cfg.seq_dir.glob("s*/*.npz")):
                print(bias_by_subject(rebuild_index(cfg)))
        if fails:
            sys.exit(1)
        return

    # ---- single-process (--shards 1)
    cfg = _build_cfg(a, shard=(0, 1))
    if a.purge_dets:
        n = sum(1 for p in cfg.det_dir.glob("s*/*.pkl") if _try_unlink(p))
        if n: print(f"[purge-dets] removed {n} .pkl files")
    if a.force:
        n = sum(1 for p in cfg.seq_dir.glob("s*/*.npz") if _try_unlink(p))
        if n: print(f"[force] removed {n} .npz files")
    run_all(cfg)
    if not a.no_index and any(cfg.seq_dir.glob("s*/*.npz")):
        print(bias_by_subject(rebuild_index(cfg)))


if __name__ == "__main__":
    main()