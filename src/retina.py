"""Retina front end: Gaussian kernels, DoG ON/OFF filtering and local light adaptation (plan §2.2, §3.4).

* ``gaussian_kernel(sigma)``: 2-D Gaussian, size ``2*ceil(3*sigma)+1``, normalized to sum 1.
* ``dog_onoff(x, sigma_c, gain)``: ``DoG = G(sigma_c) - G(2*sigma_c)`` (one combined kernel of the
  surround's size, sums to 0); ON = clip(g * ReLU(DoG * x), 0, 1), OFF = clip(g * ReLU(-DoG * x), 0, 1);
  output ``[B, 2, H, W]`` = [ON, OFF].
* ``local_adapt(counts, sigma_a, eps_rel, c_adapt)``: ``a = k / (eps_rel * mean(k) + G_a * k)``,
  ``x = clip(a / c_adapt, 0, 1)``; ``mean(k)`` is the per-image mean count, so the result is exactly
  invariant to the light level and needs no knowledge of lambda.

All filtering is ``F.conv2d`` with reflect padding (``torch`` "reflect" = edge pixel not repeated, the
same as SciPy's ``mode="mirror"``) and runs on whatever device the input is on. Kernels are symmetric,
so correlation and convolution are the same.

Gains ``g`` and ``c_adapt`` are fixed per dataset (99th percentile over all pixels of the first 5,000
clean training images, ``compute_gains``); never per image. For cifar10g every sigma is multiplied by
``cifar_sigma_scale`` (32/28) in ``dataset_params``.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F

SIGMA_S_RATIO = 2.0
N_GAIN_IMAGES = 5000
GAIN_PERCENTILE = 99.0
CIFAR_SIGMA_SCALE = 32 / 28


# --------------------------------------------------------------------------- kernels
def kernel_size(sigma: float) -> int:
    """Locked rule ``2*ceil(3*sigma)+1`` (plan §2.2)."""
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    return 2 * math.ceil(3 * float(sigma) - 1e-9) + 1


def _gaussian_np(sigma: float, size: int | None = None) -> np.ndarray:
    """Normalized 2-D Gaussian in float64 of size ``kernel_size(sigma)``, optionally zero-padded
    (centered) to ``size``."""
    k = kernel_size(sigma)
    r = np.arange(k, dtype=np.float64) - (k - 1) / 2
    g1 = np.exp(-0.5 * (r / float(sigma)) ** 2)
    g = np.outer(g1, g1)
    g /= g.sum()
    if size is not None and size != k:
        if size < k or (size - k) % 2:
            raise ValueError("can only pad a kernel to a larger odd size")
        p = (size - k) // 2
        g = np.pad(g, p)
    return g


def gaussian_kernel(sigma: float) -> torch.Tensor:
    """2-D Gaussian kernel ``[K, K]`` (float32), K = 2*ceil(3*sigma)+1, sum 1."""
    return torch.from_numpy(_gaussian_np(sigma).astype(np.float32))


def dog_kernel(sigma_c: float, ratio: float = SIGMA_S_RATIO) -> torch.Tensor:
    """Combined DoG kernel ``G(sigma_c) - G(ratio*sigma_c)`` of the surround's size ``[K_s, K_s]``
    (computed in float64, so it sums to 0 within float32 rounding)."""
    sigma_s = ratio * float(sigma_c)
    ks = kernel_size(sigma_s)
    d = _gaussian_np(sigma_c, ks) - _gaussian_np(sigma_s)
    d -= d.mean()  # remove the float64 residue so the float32 kernel sums to ~0
    return torch.from_numpy(d.astype(np.float32))


def filter2d(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Same-size 2-D filtering of every channel of ``x`` [B, C, H, W] with reflect padding."""
    if x.dim() != 4:
        raise ValueError(f"expected [B, C, H, W], got {tuple(x.shape)}")
    K = int(kernel.shape[-1])
    p = K // 2
    if p >= x.shape[-1] or p >= x.shape[-2]:
        raise ValueError(f"kernel {K}x{K} too large for reflect padding of {tuple(x.shape[-2:])}")
    B, C, H, W = x.shape
    w = kernel.to(device=x.device, dtype=x.dtype).view(1, 1, K, K)
    xp = F.pad(x.reshape(B * C, 1, H, W), (p, p, p, p), mode="reflect")
    return F.conv2d(xp, w).view(B, C, H, W)


# --------------------------------------------------------------------------- DoG ON/OFF
def dog_response(x: torch.Tensor, sigma_c: float) -> torch.Tensor:
    """Raw DoG response ``DoG * x`` [B, 1, H, W] (no gain, no rectification)."""
    return filter2d(x, dog_kernel(sigma_c))


def dog_onoff(x: torch.Tensor, sigma_c: float, gain: float) -> torch.Tensor:
    """ON/OFF channels ``[B, 2, H, W]`` in [0, 1] from an image ``x`` [B, 1, H, W] (plan §2.2)."""
    r = dog_response(x, sigma_c)
    on = torch.clamp(float(gain) * torch.relu(r), 0.0, 1.0)
    off = torch.clamp(float(gain) * torch.relu(-r), 0.0, 1.0)
    return torch.cat([on, off], dim=1)


# --------------------------------------------------------------------------- local adaptation
def adapt_raw(counts: torch.Tensor, sigma_a: float, eps_rel: float) -> torch.Tensor:
    """``a = k / (eps_rel * mean(k) + G_a * k)`` [B, 1, H, W] before the fixed gain.

    ``mean(k)`` is per image. Pixels whose denominator is 0 (only possible when the whole image has
    zero counts) are set to 0."""
    k = counts.to(torch.float32)
    mean = k.mean(dim=(1, 2, 3), keepdim=True)
    den = float(eps_rel) * mean + filter2d(k, gaussian_kernel(sigma_a))
    return torch.where(den > 0, k / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(k))


def local_adapt(counts: torch.Tensor, sigma_a: float, eps_rel: float, c_adapt: float) -> torch.Tensor:
    """Retina-like local light adaptation ``[B, 1, H, W]`` in [0, 1] (plan §2.2)."""
    return torch.clamp(adapt_raw(counts, sigma_a, eps_rel) / float(c_adapt), 0.0, 1.0)


# --------------------------------------------------------------------------- config helpers
REQUIRED = ("sigma_c", "sigma_a", "eps_rel")


def dataset_params(dataset: str, retina_cfg: Mapping | None) -> dict:
    """Effective parameters for one dataset: sigmas (CIFAR-scaled), eps_rel and the two gains.

    Values that are still ``null`` in the config come back as None (``require`` raises on them)."""
    if not retina_cfg:
        raise ValueError("retina pipelines need a retina config (configs/retina.yaml)")
    scale = float(retina_cfg.get("cifar_sigma_scale", CIFAR_SIGMA_SCALE)) if dataset == "cifar10g" else 1.0
    ratio = float(retina_cfg.get("sigma_s_ratio", SIGMA_S_RATIO))
    if ratio != SIGMA_S_RATIO:
        raise ValueError("sigma_s = 2 * sigma_c is locked (plan §2.2)")
    gains = (retina_cfg.get("gains") or {}).get(dataset) or {}

    def s(v):
        return None if v is None else float(v) * scale

    return {
        "sigma_c": s(retina_cfg.get("sigma_c")),
        "sigma_a": s(retina_cfg.get("sigma_a")),
        "eps_rel": None if retina_cfg.get("eps_rel") is None else float(retina_cfg["eps_rel"]),
        "g": None if gains.get("g") is None else float(gains["g"]),
        "c_adapt": None if gains.get("c_adapt") is None else float(gains["c_adapt"]),
        "status": retina_cfg.get("status"),
    }


def require(params: Mapping, keys, what: str) -> None:
    missing = [k for k in keys if params.get(k) is None]
    if missing:
        raise ValueError(f"{what} needs retina values {missing} (configs/retina.yaml is "
                         f"{params.get('status')!r}; Phase 3 tunes and freezes them)")


# --------------------------------------------------------------------------- gains
def p99(t: torch.Tensor) -> float:
    """99th percentile over all elements (NumPy, float64, linear interpolation)."""
    return float(np.percentile(t.detach().cpu().numpy().astype(np.float64).ravel(), GAIN_PERCENTILE))


def gain_c_adapt(clean_counts: torch.Tensor, sigma_a: float, eps_rel: float) -> float:
    """c_adapt = 99th percentile of ``a`` over all pixels of the clean training counts."""
    return p99(adapt_raw(clean_counts, sigma_a, eps_rel))


def gain_g(x_clean: torch.Tensor, sigma_c: float) -> float:
    """g = 1 / (99th percentile of max(ON_raw, OFF_raw) = |DoG * x|) over all pixels of clean images."""
    v = p99(dog_response(x_clean, sigma_c).abs())
    if v <= 0:
        raise ValueError("DoG response is 0 on the clean images; cannot set a gain")
    return 1.0 / v
