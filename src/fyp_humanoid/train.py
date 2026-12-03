"""Epoch training, reproducible checkpoints and halo-equivalent sequence inference."""

import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import RefinementConfig
from .data import HaloDataset, prepare
from .losses import objective
from .model.tcn import build_model


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = RefinementConfig(**saved["config"])
    model = build_model(config)
    model.load_state_dict(saved["model"])
    return model.to(device()).eval(), config


def predict(model, features, config, chunk_size=512):
    """Chunks include real context halos; return one result per source timestamp."""
    if chunk_size < 1 or not len(features):
        raise ValueError("positive chunk size and nonempty sequence required")
    radius = config.radius
    padded = np.pad(features, ((radius, radius), (0, 0)), mode="edge")
    padded[:radius, 63:] = 0
    padded[-radius:, 63:] = 0
    result = []
    model.eval()
    location = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(features), chunk_size):
            length = min(chunk_size, len(features) - start)
            x = torch.from_numpy(padded[start : start + length + 2 * radius]).float().to(location)
            y = model(x[None])[0, radius : radius + length]
            result.append(y.cpu().numpy() / config.scale)
    return np.concatenate(result)


def validation_mpjpe(model, recordings, config):
    values = []
    for recording in recordings:
        hands = []
        for side in range(2):
            if np.isfinite(recording.raw[:, side]).all((1, 2)).sum() < config.min_detections:
                continue
            data = prepare(recording, side, config)
            output = predict(model, data["features"], config)
            valid = data["gt_valid"][:, 1:] & data["common"][:, 1:]
            target = data["target"][:, 1:] / config.scale
            error = np.linalg.norm(output[:, 1:] - target, axis=-1)
            if valid.any():
                hands.append(float(error[valid].mean() * 1000))
        if hands:
            values.append(float(np.mean(hands)))
    if not values:
        raise ValueError("validation has no eligible targets")
    return float(np.mean(values))


def fit(train_recordings, validation, config, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = build_model(config).to(device())
    dataset = HaloDataset(train_recordings, config)
    sampler = (
        WeightedRandomSampler(dataset.sampling_weights(), len(dataset), replacement=True)
        if config.occlusion_balanced
        else None
    )
    loader = DataLoader(
        dataset, batch_size=config.batch, shuffle=sampler is None, sampler=sampler, num_workers=0
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5, min_lr=1e-6
    )
    history = []
    best, stale = float("inf"), 0
    for epoch in range(1, config.epochs + 1):
        dataset.refresh()
        if sampler is not None:
            sampler.weights.copy_(dataset.sampling_weights())
        model.train()
        losses = []
        for features, target, valid in loader:
            if not valid[..., 1:].any():
                continue
            features, target, valid = [a.to(device()) for a in (features, target, valid)]
            prediction = model(features)[
                :, config.radius : config.radius + config.supervised_length
            ]
            loss, _ = objective(prediction, target, valid, config)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        if not losses:
            raise ValueError("training epoch has no supported valid GT targets")
        score = validation_mpjpe(model, validation, config)
        scheduler.step(score)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else None,
            "val_mpjpe20": score,
            "lr": optimizer.param_groups[0]["lr"],
        }
        if sampler is not None:
            row["sampling_groups"] = dataset.sampling_counts
        history.append(row)
        print(json.dumps(row), flush=True)
        if score < best:
            best, stale = score, 0
            payload = {
                "model": model.state_dict(),
                "config": asdict(config),
                "epoch": epoch,
                "val_mpjpe20": score,
                "parameters": sum(p.numel() for p in model.parameters()),
                "preprocessing": {
                    "coordinates": "wrist_relative_camera_aligned",
                    "handedness": "left mirrored into right convention",
                    "units": "metres",
                    "fps": 30,
                    "interpolation": "offline joint-aware linear",
                    "gt_visibility_input": False,
                },
                "training_recordings": [r.key for r in train_recordings],
                "validation_recordings": [r.key for r in validation],
            }
            temporary = destination / "best.tmp"
            torch.save(payload, temporary)
            temporary.replace(destination / "best.pt")
        else:
            stale += 1
        (destination / "history.json").write_text(json.dumps(history, indent=2))
        if stale >= config.patience:
            break
    return best
