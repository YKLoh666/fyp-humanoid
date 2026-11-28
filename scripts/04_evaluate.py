"""Score the ladder (raw, Hampel+linear, +Savitzky-Golay, Kalman+RTS, learned) with sequence-level bootstrap CIs.
  python scripts/04_evaluate.py --split val --models work/models/fc_*.pt work/models/transformer_*.pt
  python scripts/04_evaluate.py --split test --final --models ...      # ONCE; a lock file blocks reruns
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import torch

from fyp_humanoid.config import Config
from fyp_humanoid.data import load_samples
from fyp_humanoid.evaluate import DEFAULT_COLS, evaluate_method, format_table, summary_table
from fyp_humanoid.ladder import load_baseline_params, make_methods, run_methods
from fyp_humanoid.train import load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="'val' = the dev validation subject(s); 'test' = held-out subjects")
    ap.add_argument("--models", nargs="*", default=[], help="checkpoints from scripts/03_train.py")
    ap.add_argument("--ref", default="raw"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = Config(**({"work_dir": a.work_dir} if a.work_dir else {}))
    lock = cfg.result_dir / "TEST_LOCK.json"

    if a.split == "test":
        if not a.final:
            sys.exit("Refusing to touch the test split without --final. Tune and select everything on --split val first.")
        if lock.exists() and not a.force:
            sys.exit(f"Test split already evaluated ({lock.read_text()}). Rerunning means tuning on test; use --force only to reproduce.")

    samples = load_samples(cfg.seq_dir, (a.split,))
    assert samples, f"no samples for split {a.split!r}"
    models = {}
    for p in a.models:
        m, tc, ck = load_checkpoint(p, a.device)
        models[Path(p).stem] = (m, tc)

    methods = make_methods(load_baseline_params(cfg.work_dir / "baselines.json"), models, a.device)
    outputs = run_methods(samples, methods)
    results = {name: evaluate_method(samples, outs) for name, outs in outputs.items()}
    ref = a.ref if a.ref in results else "raw"
    long = summary_table(results, DEFAULT_COLS, ref=ref)

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(cfg.result_dir / f"summary_{a.split}.csv", index=False)
    for name, df in results.items():
        df.to_csv(cfg.result_dir / f"per_sequence_{a.split}_{name}.csv", index=False)
    wide = format_table(long, DEFAULT_COLS)                       # full table with CIs goes to a file
    (cfg.result_dir / f"table_{a.split}.txt").write_text(wide.to_string())
    compact = format_table(long, DEFAULT_COLS, ci=False)          # terminal: means and paired deltas only
    print(f"\n{len(samples)} hand-sequences, {len({s.seq_id for s in samples})} sequences, "
          f"subjects {sorted({s.subject for s in samples})}; deltas are vs '{ref}' (negative = lower error)\n")
    import pandas as pd
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(compact.T.to_string())
    print(f"\nfull table with 95% sequence-bootstrap CIs: {cfg.result_dir / f'table_{a.split}.txt'}")
    if a.split == "test":
        lock.write_text(json.dumps(dict(when=datetime.datetime.now().isoformat(), models=a.models)))


if __name__ == "__main__":
    main()
