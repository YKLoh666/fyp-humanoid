"""Small residual TCNs over stabilized WiLoR motion; no RGB training or learned infilling."""

import hashlib
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from hand_motion._core.config import Config, NeuralConfig
from hand_motion._core.constants import ARCTIC_TO_OPENPOSE, TIP_VERTEX_IDS
from hand_motion._core.data import interpolate
from hand_motion._core.evaluation.metrics import motion_metrics
from hand_motion._core.refinement.motion import decode, interpolate_rotations, mano_layer, refine
from hand_motion._core.utils import runs

RADIUS = 15


@lru_cache(maxsize=2)
def model_digest(path, modified):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mano_digest():
    path = Config().mano_dir / "mano/MANO_RIGHT.pkl"
    return model_digest(str(path), path.stat().st_mtime_ns)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Block(nn.Module):
    def __init__(self, hidden, dilation):
        super().__init__()
        self.conv = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):
        return x + torch.nn.functional.gelu(self.norm(self.conv(x.transpose(1, 2)).transpose(1, 2)))


class ResidualModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input = nn.Linear(128, config.hidden)
        self.blocks = nn.Sequential(*[Block(config.hidden, d) for d in (1, 2, 4, 8)])
        self.head = nn.Linear(config.hidden, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return torch.tanh(self.head(self.blocks(self.input(x))))


def exponential(vector):
    """SO(3) exponential with stable derivatives at the zero-initialized head."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *vector.shape[:-1], 3, 3
    )
    angle = torch.linalg.vector_norm(vector, dim=-1)
    a = torch.sinc(angle / torch.pi)[..., None, None]
    b = (0.5 * torch.sinc(angle / (2 * torch.pi)).square())[..., None, None]
    return torch.eye(3, device=vector.device, dtype=vector.dtype) + a * skew + b * (skew @ skew)


class JointDecoder(nn.Module):
    """Exact MANO joints + five fingertips without skinning all 778 vertices per batch."""

    def __init__(self):
        super().__init__()
        layer = mano_layer(str(Config().mano_dir / "mano/MANO_RIGHT.pkl"))
        for key, value in (
            ("template", layer.v_template),
            ("shapedirs", layer.shapedirs),
            ("regressor", layer.J_regressor),
            ("parents", layer.parents),
            ("weights", layer.lbs_weights[TIP_VERTEX_IDS]),
        ):
            self.register_buffer(key, value.detach().clone())
        columns = (np.asarray(TIP_VERTEX_IDS)[:, None] * 3 + np.arange(3)).reshape(-1)
        self.register_buffer("posedirs", layer.posedirs[:, columns].detach().clone())
        self.register_buffer("mapping", torch.tensor(ARCTIC_TO_OPENPOSE))

    @torch.no_grad()
    def rest(self, beta):
        vertices = self.template + torch.einsum(
            "k,vck->vc",
            torch.as_tensor(beta, dtype=torch.float32, device=self.template.device),
            self.shapedirs,
        )
        return (self.regressor @ vertices).cpu().numpy(), vertices[TIP_VERTEX_IDS].cpu().numpy()

    def forward(self, rotations, joints, tips):
        from smplx.lbs import batch_rigid_transform

        batch, length = rotations.shape[:2]
        r = rotations.reshape(-1, 16, 3, 3)
        rest = joints[:, None].expand(-1, length, -1, -1).reshape(-1, 16, 3)
        posed, transforms = batch_rigid_transform(r, rest, self.parents, dtype=r.dtype)
        feature = (r[:, 1:] - torch.eye(3, device=r.device)).reshape(-1, 135)
        vertices = tips[:, None].expand(-1, length, -1, -1).reshape(-1, 5, 3) + (
            feature @ self.posedirs
        ).reshape(-1, 5, 3)
        skin = torch.einsum("vj,njkl->nvkl", self.weights, transforms)
        homogeneous = torch.cat((vertices, torch.ones_like(vertices[..., :1])), -1)
        vertices = (skin @ homogeneous[..., None])[..., :3, 0]
        result = torch.cat((posed, vertices), 1)[:, self.mapping]
        return (result - result[:, :1]).reshape(batch, length, 21, 3)


def prepare(recording, side, motion, decoder=None):
    base = refine(recording, side, motion, "structured_init")
    if not base["available"].any():
        return None, base
    raw = interpolate(recording.raw[:, side], base["available"])
    stable = interpolate(base["joints"], base["valid"])
    raw_rel = raw[:, 1:] - raw[:, :1]
    stable_rel = stable[:, 1:] - stable[:, :1]
    mirror = -1.0 if side == 0 else 1.0
    raw_rel[..., 0] *= mirror
    stable_rel[..., 0] *= mirror

    def representation(wrist):
        return np.column_stack((wrist[:, :2] / wrist[:, 2:3], np.log(wrist[:, 2])))

    wrist = representation(stable[:, 0])
    raw_wrist = representation(raw[:, 0])
    confidence = np.clip(np.nan_to_num(recording.confidence[:, side], nan=0.0), 0, 1)
    confidence[~base["available"]] = 0
    features = np.concatenate(
        (
            raw_rel.reshape(-1, 60) * 10,
            stable_rel.reshape(-1, 60) * 10,
            raw_wrist,
            wrist,
            confidence[:, None],
            base["available"][:, None],
        ),
        -1,
    ).astype(np.float32)
    decoder = decoder or JointDecoder()
    rest, tips = decoder.rest(base["betas"][0])
    return {
        "features": features,
        "base": base,
        "recording": recording,
        "side": side,
        "relative": stable_rel.astype(np.float32),
        "wrist": wrist.astype(np.float32),
        "rotations": base["rotations"].astype(np.float32),
        "rest": rest,
        "tips": tips,
        "mirror": np.float32(mirror),
    }, base


def forward(model, decoder, batch, delta):
    config = model.config
    if config.objective == "orientation":
        root = batch["rotations"][..., 0, :, :] @ exponential(delta * config.rotation_limit)
        rotations = torch.cat((root.unsqueeze(-3), batch["rotations"][..., 1:, :, :]), dim=-3)
        local = decoder(rotations, batch["rest"], batch["tips"])
        representation = batch["wrist"]
    else:
        local = torch.cat((torch.zeros_like(batch["relative"][..., :1, :]), batch["relative"]), -2)
        rotations = None
        limits = delta.new_tensor([config.ray_limit, config.ray_limit, config.log_depth_limit])
        representation = batch["wrist"] + delta * limits
    local = (
        local
        * torch.stack(
            (batch["mirror"], torch.ones_like(batch["mirror"]), torch.ones_like(batch["mirror"])),
            -1,
        )[:, None, None]
    )
    depth = torch.exp(representation[..., 2:3])
    wrist = torch.cat((representation[..., :2] * depth, depth), -1)
    return local, wrist, rotations


class Windows(Dataset):
    def __init__(self, prepared, config):
        self.prepared = prepared
        self.config = config
        self.windows = []
        for i, data in enumerate(prepared):
            for a, b in runs(data["base"]["valid"]):
                self.windows.extend((i, a, b, start) for start in range(a, b, config.stride))
        if not self.windows:
            raise ValueError("no neural training windows")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        i, a, b, start = self.windows[index]
        data = self.prepared[i]
        s = self.config.supervised
        inp = np.arange(start - RADIUS, start + s + RADIUS)
        features = data["features"][inp.clip(a, b - 1)].copy()
        features[(inp < a) | (inp >= b), -2:] = 0
        times = np.arange(start, start + s)
        indices = times.clip(a, b - 1)
        target = data["recording"].gt[indices, data["side"]].copy()
        valid = (times < b) & data["base"]["available"][indices] & np.isfinite(target).all((1, 2))
        target = np.nan_to_num(target)
        return {
            "features": features,
            "relative": data["relative"][indices],
            "wrist": data["wrist"][indices],
            "rotations": data["rotations"][indices],
            "rest": data["rest"],
            "tips": data["tips"],
            "mirror": data["mirror"],
            "target": target.astype(np.float32),
            "valid": valid,
        }


def masked_error(prediction, target, valid):
    expanded = valid.reshape(*valid.shape, *([1] * (prediction.ndim - valid.ndim)))
    value = torch.where(expanded, prediction - target, torch.zeros_like(prediction))
    count = valid.sum() * int(np.prod(prediction.shape[valid.ndim :]))
    return value.abs().sum() / count.clamp_min(1)


def loss(local, wrist, target, valid, delta, objective="orientation", correction_weight=0.02 / 17):
    valid = valid & torch.isfinite(target).all(-1).all(-1)
    target = torch.nan_to_num(target)
    if objective == "orientation":
        prediction = local[:, :, 1:]
        truth = (target - target[:, :, :1])[:, :, 1:]
        total = masked_error(prediction, truth, valid) / 0.03
        difference_scale = 0.003
    elif objective == "wrist":
        prediction, truth = wrist, target[:, :, 0]
        error = prediction - truth
        count = valid.sum(1, keepdim=True).clamp_min(1)
        center = (
            torch.where(valid[..., None], error, torch.zeros_like(error)).sum(1, keepdim=True)
            / count[..., None]
        )
        total = masked_error(error - center, torch.zeros_like(error), valid) / 0.005
        difference_scale = 0.005
    else:
        raise ValueError("unknown correction objective")
    for order in (1, 2):
        stencil = valid
        for _ in range(order):
            stencil = stencil[:, 1:] & stencil[:, :-1]
        total = (
            total
            + 0.5
            * masked_error(
                torch.diff(prediction, n=order, dim=1), torch.diff(truth, n=order, dim=1), stencil
            )
            / difference_scale
        )
    return total + correction_weight * delta.square().mean()


def infer_prepared(data, model, decoder, chunk_size=256):
    base = data["base"]
    result = {**base}
    joints = np.full_like(base["joints"], np.nan)
    rotations = base["rotations"].copy()
    wrist = interpolate(base["joints"][:, 0], base["valid"])
    location = next(model.parameters()).device
    for a, b in runs(base["valid"]):
        for start in range(a, b, chunk_size):
            stop = min(start + chunk_size, b)
            indices = np.arange(start - RADIUS, stop + RADIUS)
            features = data["features"][indices.clip(a, b - 1)].copy()
            features[(indices < a) | (indices >= b), -2:] = 0
            batch = {
                k: torch.as_tensor(data[k][start:stop][None], device=location)
                for k in ("relative", "wrist", "rotations")
            }
            batch.update(
                {k: torch.as_tensor(data[k][None], device=location) for k in ("rest", "tips")}
            )
            batch["mirror"] = torch.tensor([data["mirror"]], device=location)
            with torch.no_grad():
                delta = model(torch.as_tensor(features[None], device=location))[:, RADIUS:-RADIUS]
                local, w, r = forward(model, decoder, batch, delta)
            joints[start:stop] = local[0].cpu().numpy() + w[0, :, None].cpu().numpy()
            wrist[start:stop] = w[0].cpu().numpy()
            if r is not None:
                rotations[start:stop] = r[0].cpu().numpy()
    available = base["available"]
    wrist = interpolate(wrist, available)
    if model.config.objective == "orientation":
        rotations = interpolate_rotations(rotations, available)
        local = decode(
            rotations,
            base["betas"],
            np.broadcast_to(np.eye(3), (len(rotations), 3, 3)),
            data["side"],
        )
        joints = local + wrist[:, None]
        mirror = np.diag([-1, 1, 1]) if data["side"] == 0 else np.eye(3)
        result.update(rotations=rotations, wrist_rotation=mirror @ rotations[:, 0] @ mirror)
    else:
        joints = base["joints"] - base["joints"][:, :1] + wrist[:, None]
    if model.config.objective == "wrist":
        for a, b in runs(base["valid"]):
            shift = (joints[a:b, 0] - base["joints"][a:b, 0]).mean(0)
            joints[a:b] -= shift
    joints[~base["valid"]] = np.nan
    result["joints"] = joints
    return result


@lru_cache(maxsize=4)
def checkpoint(path, modified):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("schema_version") != 2:
        raise ValueError("checkpoint requires the current three-component correction schema")
    config = NeuralConfig(**saved["neural_config"])
    model = ResidualModel(config).to(device()).eval()
    model.load_state_dict(saved["model"])
    return model, JointDecoder().to(device()).eval(), saved


def validation(prepared, model, decoder, motion, reference):
    from hand_motion._core.refinement.pipeline import selection_score

    metrics = validation_reference(prepared, model, decoder, motion)
    score, feasible = selection_score(
        metrics,
        reference,
        model.config.objective,
        model.config.wrist_speed_tolerance,
    )
    return score, feasible, metrics


def train(training, validation_records, motion, config, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    decoder = JointDecoder().to(device())
    prepared, heldout = [], []
    for records, target in ((training, prepared), (validation_records, heldout)):
        for record in records:
            for side in range(2):
                raw = record.raw[:, side]
                if (
                    np.isfinite(raw).all((1, 2)) & (raw[:, 0, 2] > 0)
                ).sum() < motion.min_detections:
                    continue
                data, _ = prepare(record, side, motion, decoder)
                if data is not None:
                    target.append(data)
    if not prepared or not heldout:
        raise ValueError("eligible training and validation tracks required")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model = ResidualModel(config).to(device())
    reference = validation_reference(heldout, model.eval(), decoder, motion)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-6)
        if config.objective == "wrist"
        else None
    )
    loader = DataLoader(
        Windows(prepared, config),
        batch_size=config.batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    history, best, stale = [], float("inf"), 0
    for epoch in range(config.epochs + 1):
        model.train()
        values = []
        if epoch:
            for batch in loader:
                batch = {key: value.to(device()) for key, value in batch.items()}
                if not batch["valid"].any():
                    continue
                delta = model(batch["features"])[:, RADIUS : RADIUS + config.supervised]
                local, wrist, _ = forward(model, decoder, batch, delta)
                value = loss(
                    local,
                    wrist,
                    batch["target"],
                    batch["valid"],
                    delta,
                    config.objective,
                    config.correction_weight,
                )
                if not torch.isfinite(value):
                    raise ValueError("nonfinite correction loss")
                optimizer.zero_grad()
                value.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                values.append(value.item())
            if not values:
                raise ValueError("no supervised observations in epoch")
        model.eval()
        score, feasible, metrics = validation(heldout, model, decoder, motion, reference)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(values)) if values else None,
            "score": score,
            "feasible": feasible,
            "metrics": metrics,
        }
        history.append(row)
        print(config.objective, json.dumps(row), flush=True)
        if feasible and score < best:
            best, stale = score, 0
            saved = {
                "schema_version": 2,
                "model": model.state_dict(),
                "neural_config": asdict(config),
                "motion_config": asdict(motion),
                "mano_sha256": mano_digest(),
                "epoch": epoch,
                "score": score,
                "metrics": metrics,
                "parameters": sum(p.numel() for p in model.parameters()),
                "training": [r.key for r in training],
                "validation": [r.key for r in validation_records],
                "selection_reference": reference,
            }
            torch.save(saved, destination / "best.tmp")
            (destination / "best.tmp").replace(destination / "best.pt")
        else:
            stale += 1
        if epoch and scheduler is not None:
            scheduler.step(score)
        (destination / "history.json").write_text(json.dumps(history, indent=2))
        if stale >= config.patience:
            break
    if not (destination / "best.pt").exists():
        raise ValueError("no eligible checkpoint including initializer")
    saved = torch.load(destination / "best.pt", map_location="cpu", weights_only=False)
    selection = {key: value for key, value in saved.items() if key != "model"}
    selection.update(
        epochs_trained=history[-1]["epoch"], initialization_selected=saved["epoch"] == 0
    )
    (destination / "selection.json").write_text(json.dumps(selection, indent=2))
    print(
        f"Completed {config.objective} at epoch {history[-1]['epoch']}, selected {saved['epoch']}",
        flush=True,
    )


def validation_reference(prepared, model, decoder, motion):
    rows = {}
    for data in prepared:
        output = infer_prepared(data, model, decoder)
        record = data["recording"]
        mask = output["valid"] & data["base"]["available"]
        mask &= np.isfinite(record.gt[:, data["side"]]).all((1, 2))
        row = motion_metrics(output["joints"], record.gt[:, data["side"]], mask, record.rotations)
        rows.setdefault(record.key, []).append(row)
    return {
        key: float(
            np.nanmean([np.nanmean([hand[key] for hand in hands]) for hands in rows.values()])
        )
        for key in next(iter(rows.values()))[0]
    }
