"""Score the ladder (raw, Hampel+linear, +Savitzky-Golay, Kalman+RTS, learned) with sequence-level bootstrap CIs.
  python scripts/04_evaluate.py --split val --models work/models/fc_*.pt work/models/transformer_*.pt
  python scripts/04_evaluate.py --split test --final --models ...      # ONCE; a lock file blocks reruns
  python scripts/04_evaluate.py --split dev                            # baselines only, on train + val (diagnosis / tuning checks)
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import torch

from fyp_humanoid.config import Config
from fyp_humanoid.data import load_samples
from fyp_humanoid.evaluate import DEFAULT_COLS, evaluate_method, format_table, summary_table
from fyp_humanoid.ladder import load_baseline_params, make_methods, run_methods
from fyp_humanoid.train import load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test", "dev"], default="val",
                    help="'val' = the validation subject(s); 'dev' = train + val (use for baselines only: learned models "
                         "were fit on train, so their dev scores are optimistic); 'test' = held-out subjects")
    ap.add_argument("--models", nargs="*", default=[], help="checkpoints from scripts/03_train.py")
    ap.add_argument("--ref", default="raw"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--max-depth", type=float, help="OPTIONAL depth gate (m), as in 03_train.py: applied to ALL methods including 'raw' "
                    "(rejected detections become gaps). Results are written with a _gate<value> suffix so nothing is overwritten")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = Config(**({"work_dir": a.work_dir} if a.work_dir else {}))
    lock = cfg.result_dir / "TEST_LOCK.json"

    if a.split == "test":
        if not a.final:
            sys.exit("Refusing to touch the test split without --final. Tune and select everything on --split val first.")
        if lock.exists() and not a.force:
            sys.exit(f"Test split already evaluated ({lock.read_text()}). Rerunning means tuning on test; use --force only to reproduce.")

    if a.split == "dev" and a.models:
        print("WARNING: --split dev includes the training subjects; learned-model scores here are optimistic. "
              "Use --split val to compare learned models.")
    md = a.max_depth if a.max_depth else np.inf
    sfx = f"_gate{md:g}" if np.isfinite(md) else ""
    if sfx:
        print(f"NOTE: depth gate {md:g} m applied to ALL methods including 'raw': detections with wrist depth > {md:g} m are "
              f"treated as undetected, so 'raw' here is not untouched WiLoR output")
    samples = load_samples(cfg.seq_dir, ("train", "val") if a.split == "dev" else (a.split,), max_depth=md)
    assert samples, f"no samples for split {a.split!r}"
    models = {}
    for p in a.models:
        m, tc, ck = load_checkpoint(p, a.device)
        if getattr(tc, "max_depth", np.inf) != md:
            print(f"WARNING: {Path(p).stem} was trained with depth gate {getattr(tc, 'max_depth', np.inf):g} m but is evaluated with {md:g} m")
        models[Path(p).stem] = (m, tc)

    methods = make_methods(load_baseline_params(cfg.work_dir / "baselines.json"), models, a.device)
    outputs = run_methods(samples, methods)
    results = {name: evaluate_method(samples, outs) for name, outs in outputs.items()}
    ref = a.ref if a.ref in results else "raw"
    long = summary_table(results, DEFAULT_COLS, ref=ref)

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(cfg.result_dir / f"summary_{a.split}{sfx}.csv", index=False)
    for name, df in results.items():
        df.to_csv(cfg.result_dir / f"per_sequence_{a.split}{sfx}_{name}.csv", index=False)
    wide = format_table(long, DEFAULT_COLS)                       # full table with CIs goes to a file
    (cfg.result_dir / f"table_{a.split}{sfx}.txt").write_text(wide.to_string())
    compact = format_table(long, DEFAULT_COLS, ci=False)          # terminal: means and paired deltas only
    print(f"\n{len(samples)} hand-sequences, {len({s.seq_id for s in samples})} sequences, "
          f"subjects {sorted({s.subject for s in samples})}; deltas are vs '{ref}' (negative = lower error)\n")
    import pandas as pd
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(compact.T.to_string())
    print(f"\nfull table with 95% sequence-bootstrap CIs: {cfg.result_dir / f'table_{a.split}{sfx}.txt'}")
    if a.split == "test":
        lock.write_text(json.dumps(dict(when=datetime.datetime.now().isoformat(), models=a.models)))


if __name__ == "__main__":
    main()