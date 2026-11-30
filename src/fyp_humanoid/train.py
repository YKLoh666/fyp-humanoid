"""Training and inference for the refiners.

Training = (optional) pretraining on masked ground truth, then fine-tuning on real WiLoR detections with synthetic
gaps/outliers added. Loss and what it means: losses.py. What the models see and predict: models.py."""
import copy
import math

import numpy as np
import torch

from .data import AUX_DIM, gt_pretrain_samples, make_val_set, make_window, sample_batch, window_starts
from .losses import masked_accel_error, masked_mpjpe, refiner_loss      # masked_mpjpe re-exported for older imports
from .models import OUT_DIM, build_model, count_params
from .utils import interp_linear, mask_outside_span

D_IN = OUT_DIM + AUX_DIM


def _to(batch, device):
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


@torch.no_grad()
def val_metrics(model, val, device, acc_weight, bs=128):
    """Validation position error, acceleration error and the training objective (all metres) on the fixed val windows.
    model=None gives the interpolation baseline (the zero-residual model)."""
    if model is not None:
        model.eval()
    pos = acc = n_pos = n_acc = 0.0
    for i in range(0, len(val["x"]), bs):
        b = _to({k: v[i:i + bs] for k, v in val.items()}, device)
        pred = b["base"] if model is None else model(b["x"], b["base"])
        n = b["ok"].sum().item()
        m = (b["ok"][:, 2:] * b["ok"][:, 1:-1] * b["ok"][:, :-2]).sum().item()
        pos += masked_mpjpe(pred, b["gt"], b["ok"]).item() * n
        acc += masked_accel_error(pred, b["gt"], b["ok"]).item() * m
        n_pos += n; n_acc += m
    pos, acc = pos / max(n_pos, 1.0), acc / max(n_acc, 1.0)
    return dict(pos=pos, acc=acc, obj=pos + acc_weight * acc)


def val_loss(model, val, device, bs=128):
    """Validation MPJPE (m) only; kept for older callers."""
    return val_metrics(model, val, device, 0.0, bs)["pos"]


@torch.no_grad()
def _sanity_check(model, train_samples, tc, rng, device):
    """An untrained model must return exactly its anchor (zero-init of the output layer)."""
    model.eval()
    b = _to(sample_batch(train_samples, tc.window, 4, rng, tc), device)
    delta = (model(b["x"], b["base"]) - model.anchor(b["x"], b["base"])).abs().max().item()
    if delta > 1e-9:
        raise RuntimeError(
            f"untrained model != its anchor: max |residual| = {delta:.3e} m. "
            f"The zero-init of the output layer is not holding — check that no later "
            f"init() call overwrites it, and that dropout is off (we set model.eval() here).")
    print(f"[sanity] zero-init ok ({model.gap_mode}): untrained residual max |r| = {delta:.1e} m")
    print(f"[sanity] pos max {b['x'][..., :63].abs().max():.3f} | "
          f"aux max {b['x'][..., 63:].abs().max():.3f} | "
          f"aux mean {b['x'][..., 63:].mean():.3f}")


def _fit(model, samples, steps, tc, rng, device, val, base, log, phase, track_best=False, best=math.inf, best_state=None,
         monitor=None):
    """One training phase of `steps` optimiser steps on windows drawn from `samples`.
    track_best: early-stop on the validation objective and remember the best weights (fine-tuning). Without it the
    phase simply runs to the end. monitor=(val, base) is a second validation set that is only REPORTED (never used for
    stopping). Returns (history rows, best weights, best objective in metres)."""
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / tc.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    hist, bad, run = [], 0, None
    for step in range(1, steps + 1):
        model.train()
        b = _to(sample_batch(samples, tc.window, tc.batch, rng, tc), device)
        pred = model(b["x"], b["base"])                                   # (B, T, 63) metres
        anchor = model.anchor(b["x"], b["base"])
        acc_w = tc.acc_weight * (min(1.0, step / (tc.acc_ramp * steps)) if tc.acc_ramp > 0 else 1.0)
        loss, parts = refiner_loss(pred, b["gt"], b["ok"], acc_w, anchor, tc.res_l2)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        cur = np.array([loss.item(), parts["pos"].item(), parts["acc"].item()])
        run = cur if run is None else 0.98 * run + 0.02 * cur
        if step % tc.eval_every == 0 or step == steps:
            v = val_metrics(model, val, device, tc.acc_weight)
            res = (pred - anchor).abs().mean().item() * 100
            row = dict(phase=phase, step=step, train=run[0] * 100, train_pos=run[1] * 100, train_acc=run[2] * 100,
                       val=v["pos"] * 100, val_acc=v["acc"] * 100, val_obj=v["obj"] * 100,
                       baseline=base["pos"] * 100, baseline_obj=base["obj"] * 100, res=res)
            msg = (f"[{phase}] step {step:5d} | train {run[0] * 100:6.3f} | val MPJPE {v['pos'] * 100:6.3f} cm, "
                   f"accel {v['acc'] * 100:5.3f}, objective {v['obj'] * 100:6.3f} (baseline {base['obj'] * 100:6.3f}) "
                   f"| |res| {res:5.2f} cm")
            if monitor is not None:
                mv = val_metrics(model, monitor[0], device, tc.acc_weight)
                row.update(wilor_val=mv["pos"] * 100, wilor_val_acc=mv["acc"] * 100, wilor_val_obj=mv["obj"] * 100,
                           wilor_baseline_obj=monitor[1]["obj"] * 100)
                msg += (f" || WiLoR val (monitor only): MPJPE {mv['pos'] * 100:6.3f}, accel {mv['acc'] * 100:5.3f}, "
                        f"objective {mv['obj'] * 100:6.3f} (interp {monitor[1]['obj'] * 100:6.3f})")
            hist.append(row)
            log(msg)
            if track_best:
                if v["obj"] < best - 1e-5:
                    best, best_state, bad = v["obj"], copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= tc.patience:
                        log(f"[{phase}] early stop at step {step}")
                        break
    return hist, best_state, best


def _pretrain(model, train_samples, val_samples, val, base, tc, rng, device, log):
    """Pretraining on masked ground truth, for at most tc.pretrain_steps steps, early-stopped like fine-tuning.
    It is judged on the SAME task: held-out masked ground truth of the validation subject (not on WiLoR detections, which
    the model has not been trained on yet and which would look worse than the baseline). The best weights are restored;
    if pretraining never beats where it started on that task, it changes nothing."""
    pre = gt_pretrain_samples(train_samples)
    assert pre, "no ground-truth sequences long enough for pretraining"
    model.zero_aux_inputs()
    ptc = tc.replace(synthetic=True, outlier_p=0.0)                      # GT has no gaps of its own: always mask; no injected outliers
    pre_val_samples = gt_pretrain_samples(val_samples)
    if pre_val_samples:
        pval = make_val_set(pre_val_samples, tc.window, tc.window // 2, ptc)
        pbase = val_metrics(None, pval, device, tc.acc_weight)
        start = val_metrics(model, pval, device, tc.acc_weight)
        log(f"[pretrain] up to {tc.pretrain_steps} steps on masked ground truth ({len(pre)} hand-sequences), early-stopped on "
            f"masked GT of the validation subject ({len(pval['x'])} windows); WiLoR validation is shown after || for monitoring only | "
            f"interpolation baseline there: MPJPE {pbase['pos'] * 100:.3f} cm, objective {pbase['obj'] * 100:.3f}")
        hist, state, _ = _fit(model, pre, tc.pretrain_steps, ptc, rng, device, pval, pbase, log, "pretrain", track_best=True,
                              best=start["obj"], best_state=copy.deepcopy(model.state_dict()), monitor=(val, base))
        model.load_state_dict(state)
        return hist
    log(f"[pretrain] {tc.pretrain_steps} steps on masked ground truth; the validation subject has no usable GT, so there is "
        f"no early stopping (numbers below are on real WiLoR input)")
    return _fit(model, pre, tc.pretrain_steps, ptc, rng, device, val, base, log, "pretrain")[0]


def train_model(name, train_samples, val_samples, tc, device="cpu", log=print):
    """Train on windows with synthetic gaps/outliers; early-stop on a fixed validation set of other subjects.
    Steps: (1) optional pretraining on masked ground truth (up to tc.pretrain_steps; trained on the training subjects' GT,
    early-stopped on the validation subject's GT, with WiLoR validation reported alongside); (2) fine-tuning on the real WiLoR
    detections (train subjects) as they are, unless tc.synthetic, early-stopped on the same validation subject's WiLoR detections,
    early-stopped on the validation objective MPJPE + acc_weight * acceleration error. The model entering fine-tuning
    counts as the first candidate, so the returned model is never worse (on val) than where fine-tuning started.
    Returns (model with best weights, history list, baseline validation MPJPE in cm)."""
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    model = build_model(name, tc, D_IN).to(device)
    _sanity_check(model, train_samples, tc, rng, device)
    val = make_val_set(val_samples, tc.window, tc.window // 2, tc)
    base = val_metrics(None, val, device, tc.acc_weight)
    log(f"[train] {name} ({tc.gap_mode}): {count_params(model):,} params | {len(train_samples)} train / {len(val_samples)} val "
        f"hand-sequences | {len(val['x'])} val windows | interpolation baseline val: MPJPE {base['pos'] * 100:.3f} cm, "
        f"accel {base['acc'] * 100:.3f}, objective {base['obj'] * 100:.3f} (acc_weight {tc.acc_weight:g})")

    hist = []
    if tc.pretrain_steps > 0:
        hist += _pretrain(model, train_samples, val_samples, val, base, tc, rng, device, log)
    start = val_metrics(model, val, device, tc.acc_weight)
    h, best_state, best = _fit(model, train_samples, tc.steps, tc, rng, device, val, base, log, "finetune",
                               track_best=True, best=start["obj"], best_state=copy.deepcopy(model.state_dict()))
    hist += h
    model.load_state_dict(best_state)
    return model.eval(), hist, base["pos"] * 100


@torch.no_grad()
def refine_sample(model, s, tc, device="cpu", bs=64):
    """Whole-sequence output (T,63), no synthetic corruption. Never extrapolates:
    - each window contributes only to frames between its own first and last observed frame (two-sided context);
    - overlapping windows are combined with triangular weights;
    - a frame inside the sequence's observed span that no window could cover from both sides (a gap longer than what fits
      a window) gets the linear interpolation instead;
    - frames before the first and after the last detection are NaN."""
    model.eval()
    T, n = tc.window, len(s)
    starts = window_starts(n, T, tc.stride)
    wins = [make_window(s, a, T) for a in starts]
    preds = []
    for i in range(0, len(wins), bs):
        x = torch.from_numpy(np.stack([w["x"] for w in wins[i:i + bs]])).to(device)
        base = torch.from_numpy(np.stack([w["base"] for w in wins[i:i + bs]])).to(device)
        preds.append(model(x, base).cpu().numpy())
    preds = np.concatenate(preds)
    out, wsum = np.zeros((n, OUT_DIM)), np.zeros(n)
    tri = np.minimum(np.arange(1, T + 1), np.arange(T, 0, -1)).astype(float)
    for w, a, p in zip(wins, starts, preds):
        L = min(T, n - a)
        wt = tri[:L] * w["span"][:L]
        out[a:a + L] += (p[:L] + w["cen"]) * wt[:, None]
        wsum[a:a + L] += wt
    covered = wsum > 0
    out[covered] /= wsum[covered, None]
    if (~covered).any() and s.valid.any():
        out[~covered] = interp_linear(np.nan_to_num(s.P), s.valid)[~covered]
    return mask_outside_span(out, s.valid)


def save_checkpoint(model, name, tc, path, extra=None):
    path = __import__("pathlib").Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), name=name, tc=tc.__dict__, extra=extra or {}), path)


def load_checkpoint(path, device="cpu"):
    from .config import TrainConfig
    ck = torch.load(path, map_location=device, weights_only=False)
    d = {k: tuple(v) if isinstance(v, list) else v for k, v in ck["tc"].items()}
    d.setdefault("fc_norm", False)        # checkpoints from before the FC got LayerNorm have no such key and no such layers
    tc = TrainConfig(**d)
    model = build_model(ck["name"], tc, D_IN).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), tc, ck