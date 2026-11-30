"""Refiner models. Both take the corrupted window x (the base trajectory centred on the window's wrist mean, plus the
auxiliary features; column OUT_DIM is the 'observed' flag) and the centred base trajectory, and output
    output = anchor + head(...)
The output layer is zero-initialised, so an UNTRAINED model returns exactly its anchor.

gap_mode decides what the model sees in gaps and what the anchor is:
  'interp'     (default) gap frames carry the linear interpolation; anchor = interpolation, so an untrained model IS the
               interpolation baseline and everything learned is a correction on top of it.
  'mask_token' gap frames are replaced by one learned vector (and the observed flag is 0); anchor = detections on observed
               frames and 0 on gap frames, so the model must predict the in-between frames itself, with no interpolation
               prior (the BERT / masked-autoencoder way of handling missing data).
"""
import torch
import torch.nn as nn

POS_SCALE = 10.0          # metres -> ~decimetres inside the network (inputs/outputs stay in metres outside)
OUT_DIM = 63
VALID_COL = OUT_DIM       # index of the 'observed' flag inside x (first auxiliary column)
GAP_MODES = ("interp", "mask_token")


def _prep(x):
    return torch.cat([x[..., :OUT_DIM] * POS_SCALE, x[..., OUT_DIM:]], -1)


class _Refiner(nn.Module):
    """Shared handling of gap_mode, so FC and transformer cannot differ in it."""

    def _setup_gap_mode(self, gap_mode):
        if gap_mode not in GAP_MODES:
            raise ValueError(f"unknown gap_mode {gap_mode!r} (use one of {GAP_MODES})")
        self.gap_mode = gap_mode
        if gap_mode == "mask_token":
            self.tok = nn.Parameter(torch.zeros(OUT_DIM))      # the learned 'missing frame' vector (scaled units)

    def _inputs(self, x):
        xs = _prep(x)
        if self.gap_mode == "mask_token":
            obs = xs[..., VALID_COL:VALID_COL + 1] > 0.5
            xs = torch.cat([torch.where(obs, xs[..., :OUT_DIM], self.tok), xs[..., OUT_DIM:]], -1)
        return xs

    def anchor(self, x, base):
        """What the output is added to (and what an untrained model returns)."""
        if self.gap_mode == "mask_token":
            return base * (x[..., VALID_COL:VALID_COL + 1] > 0.5)
        return base


class FCRefiner(_Refiner):
    """Window-FC: flatten the whole window -> MLP -> output for every frame.
    (SmoothNet's FC works per channel over time; this one also sees the confidence/box features.)"""

    def __init__(self, T=64, d_in=70, hidden=512, layers=3, dropout=0.1, gap_mode="interp", norm=True):
        super().__init__()
        self._setup_gap_mode(gap_mode)
        blocks, d = [nn.Flatten()], T * d_in
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden)] + ([nn.LayerNorm(hidden)] if norm else []) + [nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*blocks)
        self.out = nn.Linear(hidden, T * OUT_DIM)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.T, self.d_in = T, d_in

    def forward(self, x, base):
        B, T, _ = x.shape
        assert T == self.T, f"FCRefiner expects windows of {self.T} frames, got {T}"
        return self.anchor(x, base) + self.out(self.net(self._inputs(x))).view(B, T, OUT_DIM) / POS_SCALE

    @torch.no_grad()
    def zero_aux_inputs(self):
        """Give the detector features (confidence, box, ...) zero influence. Used before masked-GT pretraining, where
        those inputs do not exist, so their weights are not left at random values when real detections appear."""
        w = self.net[1].weight                                  # first Linear: (hidden, T * d_in)
        w.view(w.shape[0], self.T, self.d_in)[:, :, VALID_COL + 1:] = 0.0


class TransformerRefiner(_Refiner):
    """Bidirectional transformer encoder over the window + MLP head (encoder with a lightweight decoder head)."""

    def __init__(self, T=64, d_in=70, d_model=128, layers=3, heads=4, dropout=0.1, gap_mode="interp"):
        super().__init__()
        self._setup_gap_mode(gap_mode)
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
        h = self.inp(self._inputs(x)) + self.pos[:, : x.shape[1]]
        return self.anchor(x, base) + self.head(self.enc(h)) / POS_SCALE

    @torch.no_grad()
    def zero_aux_inputs(self):
        """See FCRefiner.zero_aux_inputs."""
        self.inp.weight[:, VALID_COL + 1:] = 0.0


def build_model(name, tc, d_in):
    if name == "fc":
        return FCRefiner(tc.window, d_in, tc.fc_hidden, tc.layers, tc.dropout, tc.gap_mode, tc.fc_norm)
    if name == "transformer":
        return TransformerRefiner(tc.window, d_in, tc.d_model, tc.layers, tc.heads, tc.dropout, tc.gap_mode)
    raise ValueError(f"unknown model {name!r} (use 'fc' or 'transformer')")


def count_params(model):
    return sum(p.numel() for p in model.parameters())