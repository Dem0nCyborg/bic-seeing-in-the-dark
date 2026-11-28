"""Spike encoders: rate (Bernoulli) and latency (linear time-to-first-spike) (plan §2.2, §3.4).

``encode(x, encoding, T, generator=None)``

* ``rate``:    ``spikes[t] = Bernoulli(x)`` independently for t = 1..T. Drawn as
  ``u < x`` with ``u ~ Uniform[0, 1)``, which is exactly Bernoulli(x) for x in [0, 1].
* ``latency``: a pixel with ``x >= 0.01`` spikes once, at ``t = round((1 - x) * (T - 1))``;
  pixels with ``x < 0.01`` never spike. Deterministic, so ``generator`` is ignored.
* ``none``:    ``x`` is returned unchanged (CNN pipelines).

Rate and latency outputs are float32 ``[T, B, C, H, W]`` with values in {0, 1}.

Reproducibility across devices: CPU and CUDA random streams differ, so evaluation passes a
**CPU** ``torch.Generator`` (seed 7, plan §2.2). The uniforms are then drawn on the CPU and
the spikes are moved to ``x``'s device, which gives identical spikes on every machine.
During training ``generator=None`` and the global RNG of ``x``'s device is used (fast).
"""
from __future__ import annotations

import torch

ENCODINGS = ("rate", "latency", "none")
LATENCY_THRESHOLD = 0.01
EVAL_GENERATOR_SEED = 7


def eval_generator(seed: int = EVAL_GENERATOR_SEED) -> torch.Generator:
    """A fresh CPU generator for one evaluation pass (reset per light level / norm mode)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def rate_encode(x: torch.Tensor, T: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Bernoulli rate code. ``x`` is clipped to [0, 1] first (plan Phase 2 pitfall)."""
    x = torch.clamp(x, 0.0, 1.0)
    shape = (int(T),) + tuple(x.shape)
    if generator is None:
        u = torch.rand(shape, device=x.device, dtype=x.dtype)
        return (u < x.unsqueeze(0)).to(x.dtype)
    gdev = generator.device
    u = torch.rand(shape, generator=generator, device=gdev, dtype=torch.float32)
    spikes = u < x.detach().to(gdev, torch.float32).unsqueeze(0)   # bool: 4x less to copy
    return spikes.to(x.device).to(torch.float32)


def latency_encode(x: torch.Tensor, T: int, threshold: float = LATENCY_THRESHOLD) -> torch.Tensor:
    """Linear time-to-first-spike: one spike at ``round((1 - x) * (T - 1))`` if ``x >= threshold``."""
    x = torch.clamp(x, 0.0, 1.0)
    T = int(T)
    t_spike = torch.round((1.0 - x) * (T - 1)).long().clamp_(0, T - 1)
    active = x >= threshold
    steps = torch.arange(T, device=x.device).view((T,) + (1,) * x.dim())
    spikes = (steps == t_spike.unsqueeze(0)) & active.unsqueeze(0)
    return spikes.to(torch.float32)


def encode(x: torch.Tensor, encoding: str, T: int, generator: torch.Generator | None = None
           ) -> torch.Tensor:
    """Encode front-end output ``x`` [B, C, H, W] in [0, 1] (plan §3.4)."""
    if encoding == "rate":
        return rate_encode(x, T, generator)
    if encoding == "latency":
        return latency_encode(x, T)
    if encoding == "none":
        return x
    raise ValueError(f"unknown encoding {encoding!r}; allowed: {ENCODINGS}")
