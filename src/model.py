import math
import torch
import torch.nn as nn


def hadamard(n: int) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix (Sylvester construction), n a power of two."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def ste(w, q):
    """Straight-through estimator: forward uses q, backward passes the gradient to the latent weight w."""
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w|, values rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


def tern(w):
    return ste(w, quant_absmean(w.float()).to(w.dtype))


class WHTLayer(nn.Module):
    """y = D_k H ... H D_1 pad(x) + b with fixed orthonormal WHT H and learnable diagonals D.

    n_h = 1: D2 H D1 (2n parameters); n_h = 2: D3 H D2 H D1 (3n parameters, ACDC-style).
    The transform is a fixed matmul on GPU; its analytic cost is n*log2(n) adds (fast WHT).
    """

    def __init__(self, d_in, d_out, n_h=1, init_mult=1.0, ternary=False):
        super().__init__()
        self.ternary = ternary
        assert d_in <= d_out and d_out & (d_out - 1) == 0
        self.d_in, self.n = d_in, d_out
        self.register_buffer("H", hadamard(d_out))
        self.diags = nn.ParameterList(nn.Parameter(torch.randn(d_out) * init_mult) for _ in range(n_h + 1))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        x = torch.nn.functional.pad(x, (0, self.n - self.d_in))
        q = tern if self.ternary else (lambda w: w)
        x = x * q(self.diags[0])
        for d in list(self.diags)[1:]:
            x = (x @ self.H.to(x.dtype)) * q(d)
        return x + self.bias


class DenseLinear(nn.Linear):
    def __init__(self, d_in, d_out, init_mult=1.0, ternary=False):
        super().__init__(d_in, d_out)
        self.ternary = ternary
        nn.init.normal_(self.weight, std=init_mult / math.sqrt(d_in))
        nn.init.zeros_(self.bias)

    def forward(self, x):
        w = tern(self.weight) if self.ternary else self.weight
        return nn.functional.linear(x, w, self.bias)


class TropicalLinear(nn.Module):
    """Max-plus layer: y_j = max_i (x_i + W_ji) + b_j.

    Ops per example: in*out additions and in*out comparisons (2*in*out), the same count as a
    dense layer's in*out multiplies + in*out accumulations.
    """

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in) * (init_mult / math.sqrt(d_in)))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):                                   # x: (B, d_in)
        return (x.unsqueeze(1) + self.weight.unsqueeze(0)).amax(dim=2) + self.bias


class ParallelLayer(nn.Module):
    """Parallel residual head layer: y = relu(BN(W x)) + s * branch(x), where the branch is
    - `dense`:     relu(BN(W2 x))                       (parameter- and compute-matched control)
    - `tropical`:  BN(max_i (x_i + T_ji) + b_j)          (max-plus branch, as E000001)
    - `tropical_gate`: same branch multiplied by a learnable scalar gate initialised at 0 (ReZero-style; ablation A1)."""

    def __init__(self, d_in, d_out, branch, init_mult=1.0):
        super().__init__()
        self.main = nn.Sequential(DenseLinear(d_in, d_out, init_mult), nn.BatchNorm1d(d_out), nn.ReLU(inplace=True))
        self.branch_kind = branch
        if branch == "dense":
            self.branch = nn.Sequential(DenseLinear(d_in, d_out, init_mult), nn.BatchNorm1d(d_out), nn.ReLU(inplace=True))
        else:
            self.branch = nn.Sequential(TropicalLinear(d_in, d_out, init_mult), nn.BatchNorm1d(d_out))
        self.gate = nn.Parameter(torch.zeros(())) if branch == "tropical_gate" else None

    def forward(self, x):
        b = self.branch(x)
        if self.gate is not None:
            b = self.gate * b
        return self.main(x) + b


KINDS = ("dense", "wht", "dense_tern", "wht_tern", "tropical", "dense+tropical")


def head_layer(kind, d_in, d_out):
    if kind in ("dense", "dense_tern"):
        lin = DenseLinear(d_in, d_out, 1.0, kind == "dense_tern")
    elif kind in ("wht", "wht_tern"):
        lin = WHTLayer(d_in, d_out, 1, 1.0, kind == "wht_tern")
    elif kind == "tropical":
        lin = TropicalLinear(d_in, d_out, 1.0)
    else:
        return ParallelLayer(d_in, d_out, "tropical", 1.0)
    return nn.Sequential(lin, nn.BatchNorm1d(d_out), nn.ReLU(inplace=True))


class Head(nn.Module):
    """The two-layer head of E000002, E000013 and E000014-r2 (128 -> 256 -> 256) plus the linear classifier (256 -> 10)."""

    def __init__(self, kind):
        super().__init__()
        self.body = nn.Sequential(head_layer(kind, 128, 256), head_layer(kind, 256, 256))
        self.classifier = nn.Linear(256, 10)

    def forward(self, x):
        return self.classifier(self.body(x))
