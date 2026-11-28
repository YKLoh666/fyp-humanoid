"""Refiner models. Both take the corrupted window (x, with the interpolated base trajectory centred on the window's
wrist mean) and predict a residual on top of the base: output = base + head(...).
The output layer is zero-initialised, so an untrained model equals the interpolation baseline exactly; any training
progress is measured against that row of the ladder."""
import torch
import torch.nn as nn

POS_SCALE = 10.0          # metres -> ~decimetres inside the network (inputs/outputs stay in metres outside)
OUT_DIM = 63


def _prep(x):
    return torch.cat([x[..., :OUT_DIM] * POS_SCALE, x[..., OUT_DIM:]], -1)


class FCRefiner(nn.Module):
    """Window-FC: flatten the whole window -> MLP -> residual for every frame.
    (SmoothNet's FC works per channel over time; this one also sees the confidence/box features.)"""

    def __init__(self, T=64, d_in=70, hidden=512, layers=3, dropout=0.1):
        super().__init__()
        blocks, d = [nn.Flatten()], T * d_in
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*blocks)
        self.out = nn.Linear(hidden, T * OUT_DIM)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.T = T

    def forward(self, x, base):
        B, T, _ = x.shape
        assert T == self.T, f"FCRefiner expects windows of {self.T} frames, got {T}"
        return base + self.out(self.net(_prep(x))).view(B, T, OUT_DIM) / POS_SCALE


class TransformerRefiner(nn.Module):
    """Bidirectional transformer encoder over the window + MLP head (encoder with a lightweight decoder head)."""

    def __init__(self, T=64, d_in=70, d_model=128, layers=3, heads=4, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(d_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, T, d_model))
        nn.init.normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, OUT_DIM))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.T = T

    def forward(self, x, base):
        h = self.inp(_prep(x)) + self.pos[:, : x.shape[1]]
        return base + self.head(self.enc(h)) / POS_SCALE


def build_model(name, tc, d_in):
    if name == "fc":
        return FCRefiner(tc.window, d_in, tc.fc_hidden, tc.layers, tc.dropout)
    if name == "transformer":
        return TransformerRefiner(tc.window, d_in, tc.d_model, tc.layers, tc.heads, tc.dropout)
    raise ValueError(f"unknown model {name!r} (use 'fc' or 'transformer')")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
