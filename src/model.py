import math
import torch
import torch.nn as nn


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


class DenseLinear(nn.Linear):
    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__(d_in, d_out)
        nn.init.normal_(self.weight, std=init_mult / math.sqrt(d_in))
        nn.init.zeros_(self.bias)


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


def head_layer(kind, d_in, d_out, init_mult):
    if kind == "dense":
        return nn.Sequential(DenseLinear(d_in, d_out, init_mult), nn.BatchNorm1d(d_out), nn.ReLU(inplace=True))
    return ParallelLayer(d_in, d_out, kind.split("+")[1], init_mult)


ARMS = {  # head layer kind for both head layers
    "dense": "dense",
    "dense+dense": "dense+dense",
    "dense+tropical": "dense+tropical",
    "dense+tropical_gate": "dense+tropical_gate",
}


def conv_block(cin, cout, pool):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    """Shared conv trunk (identical across arms) + swappable 2-layer head + linear classifier."""

    def __init__(self, arm, init_mult=1.0, width=256):
        super().__init__()
        kind = ARMS[arm]
        self.trunk = nn.Sequential(
            *conv_block(3, 64, False), *conv_block(64, 64, True),
            *conv_block(64, 128, True), *conv_block(128, 128, True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(head_layer(kind, 128, width, init_mult), head_layer(kind, width, width, init_mult))
        self.classifier = nn.Linear(width, 10)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))


def head_ops_per_example(arm, width=256):
    """Counted ops of the two head layers: dense = 2*in*out; the parallel arms add a second branch of 2*in*out
    (multiply-accumulate, or add + compare for max-plus), so dense+dense and dense+tropical have the same count."""
    base = 2 * 128 * width + 2 * width * width
    return base if arm == "dense" else 2 * base
