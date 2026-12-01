"""§6 evaluation of the baseline ladder on the TEST split, with the metrics of the methodology contract (fyp_humanoid.metrics).
It trains and tunes nothing: it loads the parameters of the classical baselines (scripts/03_tune_classic.py) and the trained BiLSTM
seeds (scripts/04_train_models.py).

Methods (rows):
  oracle_gt       the GT itself: the floor for every metric (boundary jump of the true motion, bone violation of the canonical skeleton)
  raw_linear      linear interpolation, no filter                 -> what B1 starts from
  raw_hermite     Hermite/SLERP interpolation, no filter          -> what B2 starts from
  linear_1euro    B1, work/baselines/linear_1euro/best.json
  hermite_savgol  B2, work/baselines/hermite_savgol/best.json
  bilstm          B3, every seed in work/models/bilstm/seed*/; the row is the mean of the seeds' per-window sums, the per-seed
                  scores are printed below the table

Test protocols (--protocol):
  synthetic  test GT hidden where the mined occlusion masks say so + synthetic 5-60 frame gaps, noise and spikes (§5); fixed seed
  real       the real WiLoR detections of the test split (real gaps and detector noise). Models trained on GT (source 'gt') never saw
             detector features, so their aux channels are zeroed here (--keep-aux disables that)
  both       (default)
Preprocessing (canonical skeletons / mirrored left hands, mined masks) follows the protocol the BiLSTM was trained with
(work/models/bilstm/train_meta.json). Windows do not overlap (stride = window).
Aggregation: frame-weighted means, 95% CI from resampling whole sequences, paired difference to --ref (negative = better).
Outputs in work/results/eval/: summary_<protocol>.csv (long), table_<protocol>.txt, by_subject_<protocol>.csv,
windows_<protocol>_<method>.csv.gz, and optionally preds_<protocol>.npz (--save-preds) for a downstream retargeter probe.

Usage:
    uv run scripts/05_evaluation.py
    uv run scripts/05_evaluation.py --protocol real --ref hermite_savgol
Not covered: the downstream frozen-retargeter probe (§6 group 2) needs a retargeter; use --save-preds to export the outputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fyp_humanoid.model import CLASSIC, REGISTRY
from fyp_humanoid.config import Config, TrainConfig
from fyp_humanoid.data import bone_template, gt_pretrain_samples, load_samples, make_val_set
from fyp_humanoid.metrics import METRICS, by_subject, format_table, pool_seeds, score_windows, summary_table
from fyp_humanoid.protocol import Protocol


def read_json(p, hint):
    p = Path(p)
    if not p.exists():
        raise SystemExit(f"{p} missing: {hint}")
    return json.loads(p.read_text())


def load_bilstm(cfg, n_seeds):
    root = cfg.model_dir / "bilstm"
    dirs = sorted(root.glob("seed*"), key=lambda p: int(p.name[4:]))
    dirs = [d for d in dirs if (d / "model.pt").exists()]
    if not dirs:
        raise SystemExit(f"no trained BiLSTM in {root}: run scripts/04_train_models.py first")
    if n_seeds:
        dirs = dirs[:n_seeds]
    cls = REGISTRY["bilstm"][0]
    return [cls.from_dir(d) for d in dirs], [d.name for d in dirs]


def build_windows(samples, tc, protocol, mined, seed):
    """Test windows for one test protocol -> (batch with sid/t0, sid_to_seq)."""
    if protocol == "synthetic":
        samples = gt_pretrain_samples(samples, mined=mined)
        tc = tc.replace(synthetic=True)
    else:
        tc = tc.replace(synthetic=False)
    batch = make_val_set(samples, tc.window, tc.window, tc, seed=seed, with_meta=True)
    return batch, [(s.seq_id, s.subject, s.side) for s in samples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("synthetic", "real", "both"), default="both")
    ap.add_argument("--seeds", type=int, default=None, help="use only the first N saved BiLSTM seeds (default: all)")
    ap.add_argument("--ref", default="linear_1euro", help="method for the paired differences")
    ap.add_argument("--keep-aux", action="store_true", help="real protocol: do not zero the detector aux channels of the BiLSTM")
    ap.add_argument("--pinch-thr", type=float, default=15.0, help="mm of thumb-index aperture change that makes a gap a grasp transition")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args()

    cfg = Config(work_dir=Path(args.work_dir)) if args.work_dir else Config()
    tc = TrainConfig()
    out_dir = cfg.result_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    lstms, seed_names = load_bilstm(cfg, args.seeds)
    meta = read_json(cfg.model_dir / "bilstm" / "train_meta.json", "run scripts/04_train_models.py to completion")
    train_protocol = Protocol.from_dict(meta["protocol"])
    window = meta["protocol"].get("window", tc.window)
    if window != tc.window:
        tc = tc.replace(window=window, stride=max(1, window // 2))
    best = {n: read_json(cfg.work_dir / "baselines" / n / "best.json", f"run scripts/03_tune_classic.py --baseline {n}")
            for n in CLASSIC}
    for n, b in best.items():                                   # parameters must come from the protocol they are evaluated under
        p = b.get("protocol", {})
        if Protocol.from_dict(p) != train_protocol or p.get("window") != window:
            print(f"[warn] {n} was tuned under {p}, but the BiLSTM was trained under {meta['protocol']}")
    print(f"[models] BiLSTM {seed_names} (protocol {train_protocol}, window {window}, {meta['steps']} steps); "
          f"classical: {[(n, best[n]['best_params']) for n in CLASSIC]}")

    test_det = load_samples(cfg.seq_dir, splits=("test",), canonical=train_protocol.canonical)
    if not test_det:
        raise SystemExit("no test samples (subjects s05, s10): build them with scripts/01_build_dataset.py")
    template = bone_template(cfg.seq_dir)
    classical = {n: REGISTRY[n][0](**best[n]["best_params"]) for n in CLASSIC}
    protocols = ("synthetic", "real") if args.protocol == "both" else (args.protocol,)
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60)

    for proto in protocols:
        batch, sid_to_seq = build_windows(test_det, tc, proto, train_protocol.mined, seed=999)
        masked = int(((batch["x"][..., 63] < .5) & (batch["ok"] > .5)).sum())
        print(f"\n=== test protocol {proto}: {len(batch['gt'])} windows from {len(set(s[0] for s in sid_to_seq))} sequences, "
              f"{int(batch['ok'].sum())} scored frames, {masked} of them masked")
        preds = {"oracle_gt": batch["gt"], "raw_linear": batch["base"], "raw_hermite": batch["base_hs"]}
        for n, m in classical.items():
            preds[n] = m.predict(batch)
        lstm_in = dict(batch)
        if proto == "real" and train_protocol.source == "gt" and not args.keep_aux:
            lstm_in["x"] = batch["x"].copy()
            lstm_in["x"][..., 64:] = 0.0                        # the models never saw detector features
        lstm_preds = [m.predict(lstm_in) for m in lstms]

        results = {n: score_windows(p, batch, template, sid_to_seq, args.pinch_thr) for n, p in preds.items()}
        per_seed = [score_windows(p, batch, template, sid_to_seq, args.pinch_thr) for p in lstm_preds]
        results["bilstm"] = pool_seeds(per_seed)
        if args.ref not in results:
            raise SystemExit(f"--ref {args.ref!r} is not one of {list(results)}")

        long = summary_table(results, METRICS, ref=args.ref, n_boot=args.n_boot)
        table = format_table(long, METRICS)
        print(f"\n[{proto}] test split; mean [95% CI over sequences]; d = paired difference to {args.ref} (negative = better). "
              f"mm, boundary_jump in mm/frame^2\n{table.to_string()}")
        if len(per_seed) > 1:
            print("\nBiLSTM per seed:")
            for name, d in zip(seed_names, per_seed):
                s = summary_table({"s": d}, ("masked_mpjpe", "unmasked_mpjpe", "pinch_transition"))
                print(f"  {name}: " + "   ".join(f"{r['metric']} {r['mean']:.2f}" for _, r in s.iterrows()))
        bs = by_subject({k: results[k] for k in ("raw_linear", "linear_1euro", "hermite_savgol", "bilstm")})
        print("\nmasked MPJPE by subject (no CI):\n" + bs.pivot(index="subject", columns="method", values="masked_mpjpe").round(2).to_string())

        long.to_csv(out_dir / f"summary_{proto}.csv", index=False)
        (out_dir / f"table_{proto}.txt").write_text(table.to_string())
        bs.to_csv(out_dir / f"by_subject_{proto}.csv", index=False)
        for n, d in results.items():
            d.to_csv(out_dir / f"windows_{proto}_{n}.csv.gz", index=False)
        if args.save_preds:
            np.savez_compressed(out_dir / f"preds_{proto}.npz", gt=batch["gt"], ok=batch["ok"], obs=batch["x"][..., 63],
                                sid=batch["sid"], t0=batch["t0"], **{k: v.astype(np.float32) for k, v in preds.items()},
                                **{f"bilstm_{n}": p.astype(np.float32) for n, p in zip(seed_names, lstm_preds)})
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()