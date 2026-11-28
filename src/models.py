"""SNN and CNN models, MAC and SynOps counting, SNN prediction (plan §2.2, §3.4).

Architectures (layer order Conv -> MaxPool -> LIF; CNN: Conv -> MaxPool -> ReLU):

* small (MNIST, F-MNIST): Conv(in,12,5) -> Pool2 -> LIF -> Conv(12,32,5) -> Pool2 -> LIF
                          -> Linear(32*4*4, 10) -> LIF
* cifar (CIFAR-10 gray):  Conv(in,32,3,p=1) -> Pool2 -> LIF -> Conv(32,64,3,p=1) -> Pool2 -> LIF
                          -> Conv(64,128,3,p=1) -> Pool2 -> LIF -> Linear(128*4*4, 10) -> LIF

LIF: snn.Leaky(beta=0.9, threshold=1.0, fast_sigmoid(slope=25), reset "subtract", fixed beta).
No BatchNorm, no dropout.

SNN.forward(spk_in [T,B,C,H,W]) -> (spk_out [T,B,10], mem_out [T,B,10]). The network is purely
feed-forward, so it is run **layer by layer**: each conv/linear layer is applied to all T time
steps in one call, then the LIF neurons of that layer are stepped through time. This gives
exactly the same spikes, membranes and gradients as the usual step-by-step loop, but is much
faster on a GPU (tested in tests/test_models.py). Membrane states start at zero in every call,
so hidden states are reset for every batch.

After every forward, ``model.spike_counts`` = {"input": [B], "L1": [B], ..., "out": [B]}: spikes
per image summed over time and neurons (detached). "input" is the encoded input spikes.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn as nn

MODEL_TYPES = ("snn", "cnn")
MODEL_SIZE = {"mnist": "small", "fmnist": "small", "cifar10g": "cifar"}
IMAGE_SIZE = {"small": 28, "cifar": 32}
N_CLASSES = 10

# (out_channels, kernel, padding) per conv block
_ARCH = {
    "small": [(12, 5, 0), (32, 5, 0)],
    "cifar": [(32, 3, 1), (64, 3, 1), (128, 3, 1)],
}

SNN_DEFAULTS = {
    "beta": 0.9,
    "threshold": 1.0,
    "surrogate_slope": 25,
    "reset_mechanism": "subtract",
    "learn_beta": False,
}


def _conv_stack(size: str, in_channels: int) -> tuple[nn.ModuleList, int]:
    convs = nn.ModuleList()
    c_in, hw = in_channels, IMAGE_SIZE[size]
    for c_out, k, p in _ARCH[size]:
        convs.append(nn.Conv2d(c_in, c_out, k, padding=p))
        hw = (hw + 2 * p - k + 1) // 2  # conv (stride 1) then MaxPool2
        c_in = c_out
    return convs, c_in * hw * hw


def _make_lif(cfg: Mapping) -> nn.Module:
    import snntorch as snn
    from snntorch import surrogate

    return snn.Leaky(
        beta=float(cfg["beta"]),
        threshold=float(cfg["threshold"]),
        spike_grad=surrogate.fast_sigmoid(slope=float(cfg["surrogate_slope"])),
        reset_mechanism=str(cfg["reset_mechanism"]),
        learn_beta=bool(cfg["learn_beta"]),
    )


class SNN(nn.Module):
    """Spiking CNN (small or cifar size)."""

    model_type = "snn"

    def __init__(self, size: str, in_channels: int, snn_cfg: Mapping | None = None):
        super().__init__()
        if size not in _ARCH:
            raise ValueError(f"unknown model size {size!r}")
        cfg = {**SNN_DEFAULTS, **(dict(snn_cfg) if snn_cfg else {})}
        self.size, self.in_channels = size, int(in_channels)
        self.convs, n_flat = _conv_stack(size, in_channels)
        self.pool = nn.MaxPool2d(2)
        self.lifs = nn.ModuleList([_make_lif(cfg) for _ in self.convs])
        self.fc = nn.Linear(n_flat, N_CLASSES)
        self.lif_out = _make_lif(cfg)
        self.layer_names = [f"L{i + 1}" for i in range(len(self.convs))]
        self.spike_counts: dict[str, torch.Tensor] = {}

    @staticmethod
    def _run_lif(lif: nn.Module, cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Step LIF neurons through time. ``cur`` [T, B, ...] -> (spikes, membranes), same shape."""
        mem = torch.zeros_like(cur[0])  # fresh state for every batch
        spks, mems = [], []
        for t in range(cur.shape[0]):
            spk, mem = lif(cur[t], mem)
            spks.append(spk)
            mems.append(mem)
        return torch.stack(spks), torch.stack(mems)

    def forward(self, spk_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if spk_in.dim() != 5:
            raise ValueError(f"SNN expects [T,B,C,H,W], got shape {tuple(spk_in.shape)}")
        T, B = spk_in.shape[:2]
        counts = {"input": spk_in.detach().sum(dim=(0, 2, 3, 4))}
        h = spk_in
        for name, conv, lif in zip(self.layer_names, self.convs, self.lifs):
            cur = self.pool(conv(h.flatten(0, 1)))
            cur = cur.view(T, B, *cur.shape[1:])
            h, _ = self._run_lif(lif, cur)
            counts[name] = h.detach().sum(dim=(0, 2, 3, 4))
        cur = self.fc(h.flatten(2))                      # [T, B, 10]
        spk_out, mem_out = self._run_lif(self.lif_out, cur)
        counts["out"] = spk_out.detach().sum(dim=(0, 2))
        self.spike_counts = counts
        return spk_out, mem_out


class CNN(nn.Module):
    """Same layers as the SNN with ReLU, no time dimension; returns logits."""

    model_type = "cnn"

    def __init__(self, size: str, in_channels: int):
        super().__init__()
        if size not in _ARCH:
            raise ValueError(f"unknown model size {size!r}")
        self.size, self.in_channels = size, int(in_channels)
        self.convs, n_flat = _conv_stack(size, in_channels)
        self.pool = nn.MaxPool2d(2)
        self.act = nn.ReLU()
        self.fc = nn.Linear(n_flat, N_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"CNN expects [B,C,H,W], got shape {tuple(x.shape)}")
        for conv in self.convs:
            x = self.act(self.pool(conv(x)))
        return self.fc(x.flatten(1))


def build_model(model_type: str, dataset: str, in_channels: int,
                snn_cfg: Mapping | None = None) -> nn.Module:
    """SNN or CNN sized for ``dataset`` (small for mnist/fmnist, cifar for cifar10g)."""
    if dataset not in MODEL_SIZE:
        raise ValueError(f"unknown dataset {dataset!r}")
    size = MODEL_SIZE[dataset]
    if model_type == "snn":
        return SNN(size, in_channels, snn_cfg)
    if model_type == "cnn":
        return CNN(size, in_channels)
    raise ValueError(f"unknown model type {model_type!r}; allowed: {MODEL_TYPES}")


def input_shape(dataset: str, in_channels: int) -> tuple[int, int, int]:
    hw = IMAGE_SIZE[MODEL_SIZE[dataset]]
    return (int(in_channels), hw, hw)


# --------------------------------------------------------------------------- MACs
def count_macs(model: nn.Module, input_shape: Sequence[int]) -> int:
    """Multiply-accumulates per image of the conv and linear layers (pool / activations not counted).

    ``input_shape`` is [C, H, W]. For an SNN this is the cost of one time step (not used for
    energy; SNN energy uses SynOps)."""
    total = 0

    def conv_hook(m: nn.Conv2d, _inp, out):
        nonlocal total
        k = m.kernel_size[0] * m.kernel_size[1]
        total += out.shape[1] * out.shape[2] * out.shape[3] * (m.in_channels // m.groups) * k

    def linear_hook(m: nn.Linear, _inp, _out):
        nonlocal total
        total += m.in_features * m.out_features

    handles = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
    try:
        p = next(model.parameters())
        x = torch.zeros((1, *[int(s) for s in input_shape]), device=p.device, dtype=p.dtype)
        with torch.no_grad():
            model(x.unsqueeze(0) if getattr(model, "model_type", "") == "snn" else x)
    finally:
        for h in handles:
            h.remove()
    return int(total)


# --------------------------------------------------------------------------- SynOps
def fanouts(model: SNN) -> dict[str, float]:
    """Fan-out of the layer that *receives* each spike source.

    conv: C_out * k^2 / stride^2 (border effects ignored); linear: out_features.
    Keys follow spike_counts: "input" -> conv1, "L1" -> conv2, ..., last hidden -> fc."""
    out: dict[str, float] = {}
    sources = ["input"] + list(model.layer_names[:-1])
    for src, conv in zip(sources, model.convs):
        k = conv.kernel_size[0] * conv.kernel_size[1]
        s = conv.stride[0] * conv.stride[1]
        out[src] = conv.out_channels * k / s
    out[model.layer_names[-1]] = float(model.fc.out_features)
    return out


def synops(model: SNN, spike_counts: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """SynOps per image [B] = sum over layers of (input spikes to the layer) x fan-out (plan §2.2)."""
    total = None
    for src, fo in fanouts(model).items():
        term = spike_counts[src].to(torch.float64) * fo
        total = term if total is None else total + term
    return total


# --------------------------------------------------------------------------- prediction
def predict_snn(spk_out: torch.Tensor, mem_out: torch.Tensor) -> torch.Tensor:
    """Argmax of output spike counts; ties broken by output membrane summed over time.

    ``spk_out``, ``mem_out``: [T, B, 10] -> predicted class [B] (int64). With zero output spikes
    every class ties, so the membrane decides (otherwise all such images would be class 0)."""
    counts = spk_out.sum(dim=0)
    mem = mem_out.sum(dim=0)
    is_max = counts == counts.max(dim=1, keepdim=True).values
    mem = mem.masked_fill(~is_max, -math.inf)
    return mem.argmax(dim=1)
