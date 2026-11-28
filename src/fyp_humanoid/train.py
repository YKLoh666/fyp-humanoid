"""Training and inference for the refiners."""
import copy
import math

import numpy as np
import torch

from .data import AUX_DIM, make_val_set, make_window, sample_batch, window_starts
from .models import OUT_DIM, build_model, count_params

D_IN = OUT_DIM + AUX_DIM


def masked_mpjpe(pred, gt, ok):
    """Mean over scored frames of the per-frame mean joint distance (metres): the MPJPE the ladder reports."""
    B, T, _ = pred.shape
    d = torch.sqrt(((pred - gt).view(B, T, 21, 3) ** 2).sum(-1) + 1e-12).mean(-1)
    return (d * ok).sum() / ok.sum().clamp(min=1)


def _to(batch, device):
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


@torch.no_grad()
def val_loss(model, val, device, bs=128):
    """Validation MPJPE (m); model=None gives the interpolation-baseline value (zero residual)."""
    if model is not None:
        model.eval()
    tot, cnt = 0.0, 0.0
    for i in range(0, len(val["x"]), bs):
        b = _to({k: v[i:i + bs] for k, v in val.items()}, device)
        pred = b["base"] if model is None else model(b["x"], b["base"])
        n = b["ok"].sum().item()
        tot += masked_mpjpe(pred, b["gt"], b["ok"]).item() * n
        cnt += n
    return tot / max(cnt, 1.0)

@torch.no_grad()
def _sanity_check(model, train_samples, tc, rng, device):
    """Untrained model must equal the baseline exactly (zero-init of the output layer)."""
    model.eval()
    b = _to(sample_batch(train_samples, tc.window, 4, rng, tc), device)
    delta = (model(b["x"], b["base"]) - b["base"]).abs().max().item()
    if delta > 1e-9:
        raise RuntimeError(
            f"untrained model != baseline: max |residual| = {delta:.3e} m. "
            f"The zero-init of the output layer is not holding — check that no later "
            f"init() call overwrites it, and that dropout is off (we set model.eval() here)."
        )
    print(f"[sanity] zero-init ok: untrained residual max |r| = {delta:.1e} m")
    print(f"[sanity] pos max {b['x'][..., :63].abs().max():.3f} | "
          f"aux max {b['x'][..., 63:].abs().max():.3f} | "
          f"aux mean {b['x'][..., 63:].mean():.3f}")


def train_model(name, train_samples, val_samples, tc, device="cpu", log=print):
    """Train on windows with synthetic gaps/outliers; early-stop on a fixed validation set of other subjects.
    Returns (model with best weights, history list, baseline validation loss in cm)."""
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    model = build_model(name, tc, D_IN).to(device)
    _sanity_check(model, train_samples, tc, rng, device)
    val = make_val_set(val_samples, tc.window, tc.window // 2, tc)
    base_val = val_loss(None, val, device)
    log(f"[train] {name}: {count_params(model):,} params | {len(train_samples)} train / {len(val_samples)} val "
        f"hand-sequences | {len(val['x'])} val windows | interpolation baseline val MPJPE {base_val * 100:.3f} cm")

    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / tc.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / tc.steps))))
    best, best_state, bad, hist = base_val, copy.deepcopy(model.state_dict()), 0, []
    run = 0.0
    for step in range(1, tc.steps + 1):
        model.train()
        b = _to(sample_batch(train_samples, tc.window, tc.batch, rng, tc), device)

        pred = model(b["x"], b["base"])                                   # (B, T, 63) metres
        res  = pred - b["base"]                                           # residual, metres
        loss = masked_mpjpe(pred, b["gt"], b["ok"]) + tc.res_l2 * (res ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % tc.eval_every == 0 or step == tc.steps:
            v = val_loss(model, val, device)
            hist.append(dict(step=step, train=run * 100, val=v * 100,
                             baseline=base_val * 100, res=res.abs().mean().item() * 100))
            log(f"[train] step {step:5d} | train {run * 100:6.3f} cm | val {v * 100:6.3f} cm "
                f"| baseline {base_val * 100:6.3f} cm | |res| {res.abs().mean().item() * 100:5.2f} cm")
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= tc.patience:
                    log(f"[train] early stop at step {step}")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), hist, base_val * 100


@torch.no_grad()
def refine_sample(model, s, tc, device="cpu", bs=64):
    """Whole-sequence output (T,63): overlapping windows combined with triangular weights, no synthetic corruption."""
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
        out[a:a + L] += (p[:L] + w["cen"]) * tri[:L, None]
        wsum[a:a + L] += tri[:L]
    return out / wsum[:, None]


def save_checkpoint(model, name, tc, path, extra=None):
    path = __import__("pathlib").Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), name=name, tc=tc.__dict__, extra=extra or {}), path)


def load_checkpoint(path, device="cpu"):
    from .config import TrainConfig
    ck = torch.load(path, map_location=device, weights_only=False)
    tc = TrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["tc"].items()})
    model = build_model(ck["name"], tc, D_IN).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), tc, ck
