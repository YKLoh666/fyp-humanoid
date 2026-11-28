# %% [markdown]
# # Explore one sequence: raw vs classical vs learned
# Percent-format script: open in VS Code / Jupytext as a notebook. Run `scripts/01..03` first.

# %%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from fyp_humanoid.config import Config
from fyp_humanoid.data import load_sequence, make_sample
from fyp_humanoid.evaluate import score_sample
from fyp_humanoid.ladder import load_baseline_params, make_methods
from fyp_humanoid.train import load_checkpoint
from fyp_humanoid.viz import visualize

cfg = Config()
SEQ = "s09/box_use_01"                                   # any sequence under work/seqs
CKPTS = sorted(cfg.model_dir.glob("*.pt"))[:2]

# %%
subj, seq = SEQ.split("/")
d = load_sequence(cfg.seq_dir / subj / f"{seq}.npz")
sample = make_sample(d, "right")
models = {p.stem: load_checkpoint(p)[:2] for p in CKPTS}
methods = make_methods(load_baseline_params(cfg.work_dir / "baselines.json"), models)
outs = {name: fn(sample) for name, fn in methods.items()}

# %% wrist error over time (cm); shaded = frames not detected
fig, ax = plt.subplots(figsize=(11, 4))
G = sample.G.reshape(len(sample), 21, 3)
for name, Y in outs.items():
    err = np.linalg.norm(Y.reshape(-1, 21, 3)[:, 0] - G[:, 0], axis=1) * 100
    ax.plot(err, label=name, lw=1)
for a in np.flatnonzero(~sample.valid):
    ax.axvspan(a - .5, a + .5, color="grey", alpha=.15, lw=0)
ax.set_ylim(0, 15); ax.set_xlabel("frame"); ax.set_ylabel("wrist error (cm)"); ax.legend(ncol=3)

# %% scores
for name, Y in outs.items():
    r = score_sample(sample, Y)
    print(f"{name:28s} obs {r['obs_mpjpe']:.2f} | out {r['out_mpjpe']:.2f} | gap {r['gap_mpjpe']:.2f} | jitter {r['jitter_obs']:.2f}")

# %% 3D comparison (both hands; left hand shown only if it passes QA)
n = len(sample)
nan = np.full((n, 21, 3), np.nan)
sources = {"GT": {"left": d["left_gt_cam"], "right": d["right_gt_cam"]}}
for name, Y in outs.items():
    sources[name] = {"left": nan, "right": Y.reshape(n, 21, 3)}
visualize(sources, stride=2, title=SEQ).show()
