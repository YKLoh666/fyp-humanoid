import argparse
from pathlib import Path

import pandas as pd
import torch

from fyp_humanoid.config import Config, TrainConfig
from fyp_humanoid.data import load_samples
from fyp_humanoid.train import save_checkpoint, train_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["fc", "transformer"], required=True)
    ap.add_argument("--val-subject", nargs="*", help="default: the config's val subjects")
    ap.add_argument("--steps", type=int); ap.add_argument("--seed", type=int)
    ap.add_argument("--window", type=int); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--work-dir", type=Path)
    a = ap.parse_args()

    cfg = Config(**({"work_dir": a.work_dir} if a.work_dir else {}))
    tkw = dict()
    if a.seed is not None: tkw["seed"] = a.seed
    if a.steps: tkw["steps"] = a.steps
    if a.window: tkw["window"] = a.window
    tc = TrainConfig(**tkw)

    val_subjects = tuple(a.val_subject or cfg.val_subjects)
    dev = load_samples(cfg.seq_dir, ("train", "val"))
    train = [s for s in dev if s.subject not in val_subjects]
    val = [s for s in dev if s.subject in val_subjects]
    assert train and val, f"empty train ({len(train)}) or val ({len(val)}) for val subjects {val_subjects}"
    print(f"val subjects {val_subjects}; train subjects {sorted({s.subject for s in train})}")

    model, hist, base_val = train_model(a.model, train, val, tc, a.device)
    tag = f"{a.model}_val{'-'.join(val_subjects)}_seed{tc.seed}"
    save_checkpoint(model, a.model, tc, cfg.model_dir / f"{tag}.pt", extra=dict(val_subjects=val_subjects, baseline_val_cm=base_val))
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(cfg.result_dir / f"history_{tag}.csv", index=False)
    print(f"saved {cfg.model_dir / (tag + '.pt')}")


if __name__ == "__main__":
    main()
