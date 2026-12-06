"""Command-line orchestration for ARCTIC pairing and prediction caches."""

import os
import subprocess
import sys
import time
from pathlib import Path

from tqdm.auto import tqdm

from hand_motion._core.data.arctic.discovery import discover_sequences, freeze_splits, select_sequences
from hand_motion._core.data.build import det_cache_path, is_done, run_all
from hand_motion._core.config import Config
from hand_motion._core.data.diagnostics import bias_by_subject, rebuild_index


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
    kw = {
        "cap_per_subject": a.cap or None,
        "cache_only": a.cache_only,
        "force_rebuild": a.force,
        "max_seqs": a.smoke or None,
        "wilor_dtype": a.dtype,
        "only_subjects": tuple(a.subjects) if a.subjects else None,
        "view_type": a.view_type,
        "fps": a.fps,
        "mine_mesh_occlusion": not a.no_mesh_occlusion,
        "obj_mesh_dir": str(a.obj_mesh_dir) if a.obj_mesh_dir is not None else None,
    }
    for k, v in (("data_root", a.data_root), ("mano_dir", a.mano_dir), ("work_dir", a.work_dir)):
        if v is not None:
            kw[k] = v
    kw.update(overrides)
    return Config(**kw)


# --------------------------------------------------------------------- sharding
def _shard_child_cmd(a, i: int, m: int) -> list[str]:
    """Rebuild the same CLI for one shard; parent's
    purge already ran, and the parent rebuilds the index."""
    cmd = [sys.executable, "-m", "hand_motion.cli", "build"]
    if a.data_root:
        cmd += ["--data-root", str(a.data_root)]
    if a.mano_dir:
        cmd += ["--mano-dir", str(a.mano_dir)]
    if a.work_dir:
        cmd += ["--work-dir", str(a.work_dir)]
    if a.obj_mesh_dir:
        cmd += ["--obj-mesh-dir", str(a.obj_mesh_dir)]
    if a.subjects:
        cmd += ["--subjects", *a.subjects]
    if a.no_mesh_occlusion:
        cmd += ["--no-mesh-occlusion"]
    if a.cache_only:
        cmd += ["--cache-only"]
    if a.force:
        cmd += ["--force"]
    if a.view_type != "ego":
        cmd += ["--view-type", a.view_type]
    if a.fps != 30:
        cmd += ["--fps", str(a.fps)]
    if a.smoke:
        cmd += ["--smoke", str(a.smoke)]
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
    cfg_pre = _build_cfg(a, max_seqs=None)  # discovery sees ALL seqs
    cfg_pre.work_dir.mkdir(parents=True, exist_ok=True)
    log_dir = cfg_pre.work_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    _preflight_freeze_splits(cfg_pre)

    print(f"[parent] launching {n_shards} shards, logs under {log_dir}/")
    procs = []
    completed, t0 = set(), time.perf_counter()
    try:
        for i in range(n_shards):
            log_path = log_dir / f"shard{i}_of{n_shards}.log"
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    _shard_child_cmd(a, i, n_shards), stdout=log, stderr=subprocess.STDOUT
                )
            procs.append((i, process, log_path))
            print(f"[parent] shard {i}/{n_shards}  pid={process.pid}  log={log_path}")

        with tqdm(total=n_shards, desc="shards", unit="shard", smoothing=0) as bar:
            while len(completed) < n_shards:
                for i, process, _ in procs:
                    if i not in completed and process.poll() is not None:
                        completed.add(i)
                        bar.update(1)
                if len(completed) < n_shards:
                    time.sleep(0.5)
    except BaseException:
        running = [process for _, process, _ in procs if process.poll() is None]
        for process in running:
            process.terminate()
        for process in running:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise

    elapsed = time.perf_counter() - t0
    fails = [(i, p.returncode, lp) for i, p, lp in procs if p.returncode != 0]
    if fails:
        print(f"\n[parent] {len(fails)} shard(s) failed after {elapsed:.0f}s:")
        for i, rc, lp in fails:
            print(f"  shard {i}: rc={rc}  log={lp}")
    else:
        print(f"\n[parent] all {n_shards} shards completed in {elapsed:.0f}s")
    return fails


# --------------------------------------------------------------------- main
def add_arguments(ap):
    # ---- data locations
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--mano-dir", type=Path)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument(
        "--obj-mesh-dir",
        type=Path,
        help="ARCTIC meta/object_vtemplates directory for mesh-raycast occlusion",
    )

    # ---- selection
    ap.add_argument("--cap", type=int, default=12, help="recordings per subject; 0 = all eligible")
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help="only use existing prediction caches; never run WiLoR",
    )
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--dtype", default="float32")

    # ---- sharding
    ap.add_argument(
        "--shard",
        default=None,
        help="i/m: this process handles every m-th selected sequence "
        "(manual single-shard; used internally by --shards)",
    )
    ap.add_argument(
        "--shards",
        type=int,
        default=None,
        metavar="N",
        help=f"auto-shard into N parallel workers "
        f"(default: {_auto_shards()} from this machine; --shards 1 = single process)",
    )

    # ---- modes
    ap.add_argument("--dry-run", action="store_true", help="read-only report; ignores --shards")
    ap.add_argument(
        "--smoke", type=int, default=0, metavar="N", help="run only N sequences end-to-end"
    )

    # ---- action flags
    ap.add_argument(
        "--force",
        action="store_true",
        help="rebuild selected pairs, replacing each only after success",
    )
    ap.add_argument("--purge-dets", action="store_true")

    # ---- mining
    ap.add_argument("--view-type", default="ego", choices=("ego", "exo"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-mesh-occlusion", action="store_true")

    # ---- post-processing
    ap.add_argument("--no-index", action="store_true")


def run(a, ap):
    if a.shard is not None and a.shards is not None:
        ap.error("--shard and --shards are mutually exclusive")

    if min(a.cap, a.smoke) < 0:
        ap.error("--cap and --smoke must be nonnegative")
    if a.shards is not None and a.shards < 1:
        ap.error("--shards must be positive")
    if a.cache_only and a.purge_dets:
        ap.error("--cache-only cannot be combined with --purge-dets")
    if a.dry_run:
        cfg = _build_cfg(a)
        seqs, _ = discover_sequences(cfg)
        eligible = [q for q in seqs if not cfg.cache_only or det_cache_path(cfg, q).exists()]
        selected = select_sequences(cfg, eligible)
        print("READ-ONLY PREVIEW: no inference, writes, split freezing or deletion")
        print(
            f"Discovered: {len(seqs)}; cache-eligible: {len(eligible)}; selected: {len(selected)}"
        )
        for subject in sorted({q.subject for q in selected}):
            group = [q for q in selected if q.subject == subject]
            cached = sum(det_cache_path(cfg, q).exists() for q in group)
            ready = sum(is_done(cfg, q) for q in group)
            to_build = len(group) if a.force else len(group) - ready
            print(
                f"{subject}: {len(group)} selected; {cached} caches present; {ready} compatible pairs; {to_build} to build"
            )
        print(
            "Cache content/metadata is checked during building; mismatches fail without inference in cache-only mode."
        )
        return

    shard = (0, 1)
    if a.shard is not None:
        try:
            i, n = map(int, a.shard.split("/"))
            if not 0 <= i < n:
                raise ValueError
            shard = i, n
        except ValueError:
            ap.error("--shard requires i/n with 0 <= i < n")

    cfg = _build_cfg(a, shard=shard)
    if a.purge_dets:
        count = sum(_try_unlink(p) for p in cfg.det_dir.glob("s*/*.pkl"))
        print(f"[purge-dets] removed {count} .pkl files")

    workers = a.shards or _auto_shards()
    if a.shard is None and workers > 1:
        failures = _run_sharded(a, workers)
    else:
        _, failures = run_all(cfg)
    if failures:
        raise SystemExit(1)
    if not a.no_index and any(cfg.seq_dir.glob("s*/*.npz")):
        print(bias_by_subject(rebuild_index(cfg)))
