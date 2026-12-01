"""§6 Baseline 3 — Unconstrained Bidirectional LSTM.

No wrist decoupling, no task-space losses, no bone-length loss (per §6 B3).
Trained with a plain masked MPJPE objective.

Hyperparameters (Optuna):
    hidden_dim, num_layers, dropout, lr, batch, weight_decay,
    use_aux   whether the detector features in `x[..., 63:]` are used
"""
import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .base import Baseline


class _BiLSTM(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.rnn = nn.LSTM(
            in_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * hidden_dim, 63)

    def forward(self, x):
        out, _ = self.rnn(x)          # (B, T, 2H); the (h, c) state is discarded
        return self.head(out)          # (B, T, 63)


def _masked_mpjpe(pred, gt, ok):
    d = (pred - gt).reshape(*pred.shape[:-1], 21, 3)
    err = d.norm(dim=-1).mean(dim=-1)           # (B, T): mean over joints of the per-joint L2 distance
    return (err * ok).sum() / (ok.sum() + 1e-9)


class BiLSTMBaseline(Baseline):
    name = "bilstm"

    def __init__(self, hidden_dim=128, num_layers=2, dropout=0.1,
                 lr=1e-3, batch=64, weight_decay=1e-4, use_aux=True,
                 device="cuda", **_unused):
        super().__init__(hidden_dim=hidden_dim, num_layers=num_layers,
                         dropout=dropout, lr=lr, batch=batch,
                         weight_decay=weight_decay, use_aux=use_aux)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = None
        self.best_val_mm_ = None

    # ---- helpers -----------------------------------------------------
    def _in_dim(self):
        return 70 if self.params["use_aux"] else 63

    def _select_input(self, batch):
        x = batch["x"]
        if not self.params["use_aux"]:
            x = x[..., :63]
        return x

    def _build_model(self):
        self.model = _BiLSTM(
            self._in_dim(), self.params["hidden_dim"],
            self.params["num_layers"], self.params["dropout"],
        ).to(self.device)

    # ---- training ----------------------------------------------------
    def fit(self, train_samples, tc, *, val_windows=None, trial=None, verbose=True, desc="train"):
        from fyp_humanoid.data import sample_batch
        if not train_samples:
            raise RuntimeError(f"{type(self).__name__}.fit: no train samples")

        self._build_model()
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.params["lr"],
            weight_decay=self.params["weight_decay"],
        )
        rng = np.random.default_rng(tc.seed)
        B = int(self.params["batch"])

        vx, vgt, vok = None, None, None
        if val_windows is not None:
            vx  = torch.from_numpy(self._select_input(val_windows)).float().to(self.device)
            vgt = torch.from_numpy(val_windows["gt"]).float().to(self.device)
            vok = torch.from_numpy(val_windows["ok"]).float().to(self.device)

        best_val, best_state = float("inf"), None
        bar = tqdm(range(1, tc.steps + 1), desc=desc, disable=not verbose, mininterval=2.0, dynamic_ncols=True)
        for step in bar:
            self.model.train()
            b = sample_batch(train_samples, tc.window, B, rng, tc)
            x  = torch.from_numpy(self._select_input(b)).float().to(self.device)
            gt = torch.from_numpy(b["gt"]).float().to(self.device)
            ok = torch.from_numpy(b["ok"]).float().to(self.device)
            loss = _masked_mpjpe(self.model(x), gt, ok)
            opt.zero_grad(); loss.backward(); opt.step()

            if vx is not None and (step % tc.eval_every == 0 or step == tc.steps):
                self.model.eval()
                with torch.no_grad():
                    pred = self.model(vx)
                    val_loss = _masked_mpjpe(pred, vgt, vok).item() * 1000.0   # mm
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                if trial is not None:
                    trial.report(val_loss, step)
                    import optuna
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                bar.set_postfix(train=f"{loss.item() * 1000:.1f}", val=f"{val_loss:.2f}", best=f"{best_val:.2f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_val_mm_ = best_val
        return self

    # ---- inference ---------------------------------------------------
    def predict(self, batch):
        if self.model is None:
            raise RuntimeError(f"{type(self).__name__}.predict called before fit/load")
        self.model.eval()
        x = self._select_input(batch)
        squeeze = x.ndim == 2
        if squeeze:
            x = x[None]
        with torch.no_grad():
            xt = torch.from_numpy(np.ascontiguousarray(x)).float().to(self.device)
            out = self.model(xt).cpu().numpy()
        return out[0] if squeeze else out

    # ---- persistence -------------------------------------------------
    def save(self, path):
        super().save(path)
        if self.model is not None:
            torch.save(self.model.state_dict(), __import__("pathlib").Path(path) / "model.pt")

    def load(self, path):
        from pathlib import Path
        self._build_model()
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", map_location=self.device))
        return self

    @classmethod
    def from_dir(cls, path):
        return super().from_dir(path).load(path)