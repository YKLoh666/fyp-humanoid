# %% [markdown]
# # Explore wrist-relative refinement
# Build paired sequences and train a checkpoint before running this notebook.

# %%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from fyp_humanoid.config import Config
from fyp_humanoid.data import load_recording, prepare
from fyp_humanoid.train import checkpoint, predict
from fyp_humanoid.evaluate import classical
from fyp_humanoid.metrics import pose_metrics

cfg = Config()
sequence = "s07/scissors_grab_01"
model, settings = checkpoint(Path("work/refinement/default/best.pt"))
recording = load_recording(cfg.seq_dir / (sequence + ".npz"), cfg)
side = 1  # right; 0 = left (canonical mirror is applied by prepare)
data = prepare(recording, side, settings)
outputs = {name: classical(data, name) for name in ("linear", "savgol")}
outputs["mk_tcn"] = predict(model, data["features"], settings)
target = data["target"] / settings.scale
mask = data["common"] & data["gt_valid"]

# %%
fig, ax = plt.subplots(figsize=(11, 4))
for name, pose in outputs.items():
    error = np.linalg.norm(pose[:, 1:] - target[:, 1:], axis=-1) * 1000
    error[~mask[:, 1:]] = np.nan
    counts = np.isfinite(error).sum(-1)
    mean = np.divide(np.nansum(error, axis=-1), counts,
                     out=np.full(len(error), np.nan), where=counts > 0)
    ax.plot(recording.frame_indices, mean, label=name, lw=1)
    print(name, pose_metrics(pose, target, mask, recording.rotations, left=side == 0))
ax.set_xlabel("Original RGB frame")
ax.set_ylabel("Wrist-relative MPJPE20 (mm)")
ax.legend()
plt.show()

# %% [markdown]
# Generate synchronized HTML + MP4 for all classical methods and supplied checkpoints:
# `uv run hand-motion visualise --split val --sequence s07/scissors_grab_01
# --checkpoint work/refinement/default/best.pt --output work/refinement/visualisation`
