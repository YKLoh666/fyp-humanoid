"""Residual dilated TCN and a coordinate-wise SmoothNet adaptation."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    def __init__(self, hidden, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        update = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.dropout(F.gelu(self.norm(update)))


class ResidualTCN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input = nn.Linear(63 if config.model == "vanilla_tcn" else 85, config.hidden)
        dilations = [2**i for i in range((config.receptive_field + 1).bit_length() - 2)]
        self.blocks = nn.Sequential(
            *[TemporalBlock(config.hidden, dilation, config.dropout) for dilation in dilations]
        )
        self.output = nn.Linear(config.hidden, 60)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        coordinates = features[..., :63]
        if self.config.model == "vanilla_tcn":
            inputs = coordinates
        else:
            inputs = features.clone()
            if not self.config.use_mask:
                inputs[..., 63:84] = 0
            if not self.config.use_confidence:
                inputs[..., 84] = 0
        residual = self.output(self.blocks(self.input(inputs))).unflatten(-1, (20, 3))
        fingers = coordinates.unflatten(-1, (21, 3))[..., 1:, :] + residual
        wrist = torch.zeros_like(fingers[..., :1, :])
        return torch.cat((wrist, fingers), -2)


class MLPBlock(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Dropout(dropout),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden // 2, hidden),
            nn.Dropout(dropout),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return x + self.layers(x)


class SmoothNet(nn.Module):
    """Shared temporal MLP per coordinate, adapted to one centre output."""

    def __init__(self, config):
        super().__init__()
        self.radius = config.radius
        self.layers = nn.Sequential(
            nn.Linear(config.receptive_field, config.hidden),
            nn.LeakyReLU(0.1),
            MLPBlock(config.hidden, config.dropout),
            MLPBlock(config.hidden, config.dropout),
            MLPBlock(config.hidden, config.dropout),
            nn.Linear(config.hidden, 1),
        )

    def forward(self, features):
        coordinates = features[..., 3:63].transpose(1, 2)
        padded = F.pad(coordinates, (self.radius, self.radius), mode="replicate")
        windows = padded.unfold(-1, 2 * self.radius + 1, 1)
        fingers = self.layers(windows).squeeze(-1).transpose(1, 2).unflatten(-1, (20, 3))
        return torch.cat((torch.zeros_like(fingers[..., :1, :]), fingers), -2)


def build_model(config):
    return SmoothNet(config) if config.model == "smoothnet" else ResidualTCN(config)
