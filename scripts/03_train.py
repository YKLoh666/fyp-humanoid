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
    ap.add_argument("--window", type=int)
    ap.add_argument("--acc-weight", type=float, help="weight of the GT-relative acceleration loss (0 = position loss only)")
    ap.add_argument("--gap-mode", choices=["interp", "mask_token"], help="interp: model sees interpolation in gaps; mask_token: learned token")
    ap.add_argument("--pretrain-steps", type=int, help="max steps of pretraining on masked ground truth (early-stopped) before fine-tuning (0 = none)")
    ap.add_argument("--fc-hidden", type=int, help="hidden width of the FC model (default 128; see docs/MODELS.md on why this matters)")
    ap.add_argument("--batch", type=int, help="windows per step (the acceleration term is noisy: small batches can leave the model frozen)")
    ap.add_argument("--acc-ramp", type=float, help="fraction of fine-tuning steps over which the acceleration weight ramps up from 0")
    ap.add_argument("--synthetic", action="store_true", help="add synthetic gaps/outliers to the fine-tuning input (default: real WiLoR windows only)")
    ap.add_argument("--max-depth", type=float, help="OPTIONAL: treat detections whose wrist is farther than this many metres as undetected "
                    "(off by default; e.g. 1.5). Applies to training and validation data; evaluate with the same value")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--work-dir", type=Path)
    a = ap.parse_args()

    cfg = Config(**({"work_dir": a.work_dir} if a.work_dir else {}))
    tkw = dict()
    if a.seed is not None: tkw["seed"] = a.seed
    if a.steps: tkw["steps"] = a.steps
    if a.window: tkw["window"] = a.window
    if a.acc_weight is not None: tkw["acc_weight"] = a.acc_weight
    if a.gap_mode: tkw["gap_mode"] = a.gap_mode
    if a.fc_hidden: tkw["fc_hidden"] = a.fc_hidden
    if a.batch: tkw["batch"] = a.batch
    if a.acc_ramp is not None: tkw["acc_ramp"] = a.acc_ramp
    if a.synthetic: tkw["synthetic"] = True
    if a.pretrain_steps is not None: tkw["pretrain_steps"] = a.pretrain_steps
    md = a.max_depth if a.max_depth else float("inf")
    tkw["max_depth"] = md
    tc = TrainConfig(**tkw)

    val_subjects = tuple(a.val_subject or cfg.val_subjects)
    if md < float("inf"):
        print(f"NOTE: depth gate on: detections with wrist depth > {md:g} m are treated as undetected")
    dev = load_samples(cfg.seq_dir, ("train", "val"), max_depth=md)
    train = [s for s in dev if s.subject not in val_subjects]
    val = [s for s in dev if s.subject in val_subjects]
    assert train and val, f"empty train ({len(train)}) or val ({len(val)}) for val subjects {val_subjects}"
    print(f"val subjects {val_subjects}; train subjects {sorted({s.subject for s in train})}")

    model, hist, base_val = train_model(a.model, train, val, tc, a.device)
    variant = (f"-h{tc.fc_hidden}" if a.model == "fc" and a.fc_hidden else "") + ("-mask" if tc.gap_mode == "mask_token" else "") \
        + (f"-pre{tc.pretrain_steps}" if tc.pretrain_steps else "") + ("-syn" if tc.synthetic else "") + (f"-gate{md:g}" if md < float("inf") else "")
    tag = f"{a.model}{variant}_acc{tc.acc_weight:g}_val{'-'.join(val_subjects)}_seed{tc.seed}"   # e.g. fc-pre1000_acc1_vals09_seed0
    save_checkpoint(model, a.model, tc, cfg.model_dir / f"{tag}.pt", extra=dict(val_subjects=val_subjects, baseline_val_cm=base_val))
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(cfg.result_dir / f"history_{tag}.csv", index=False)
    print(f"saved {cfg.model_dir / (tag + '.pt')}")


if __name__ == "__main__":
    main()