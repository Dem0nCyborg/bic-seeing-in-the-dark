"""Photon-noise low-light simulator and the fixed / global normalizations (plan §2.2, §3.4).

Noise model:  k = Poisson(lambda * I);  if sigma_read > 0: k = max(k + Normal(0, sigma_read^2), 0).
Clean input:  noise-free counts at the reference exposure, k_clean = LAMBDA_REF * I.

Test and validation noise is generated with NumPy only (never torch.poisson), seeded with
``np.random.default_rng([2026, dataset_id, split_id, level_index, int(sigma_read)])``, so every
pipeline and every machine sees exactly the same noisy images.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable

import numpy as np
import torch

from .data import DATASET_IDS, get_dataset_numpy

LAMBDA_REF = 1000
PHOTONS = [math.inf, 1000, 300, 100, 30, 10, 3, 1]
SIGMA_READ = (0, 1)
NOISE_SEED_BASE = 2026
SPLIT_IDS = {"val": 0, "test": 1}
NORM_MODES = ("fixed", "global")  # "local" lives in src.retina (Phase 3)


def _is_clean(photons: float) -> bool:
    return math.isinf(float(photons))


def _as_float64(images) -> np.ndarray:
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    return np.asarray(images, dtype=np.float64)


def _check_level(photons: float, sigma_read: float) -> None:
    if not any(float(photons) == float(p) for p in PHOTONS):
        raise ValueError(f"photons={photons!r} not in PHOTONS {PHOTONS}")
    if sigma_read < 0:
        raise ValueError("sigma_read must be >= 0")
    if _is_clean(photons) and sigma_read != 0:
        raise ValueError("clean (photons=inf) is never noised; use sigma_read=0")


def level_index(photons: float) -> int:
    """Index of ``photons`` in PHOTONS (inf -> 0, 1000 -> 1, ..., 1 -> 7)."""
    for i, p in enumerate(PHOTONS):
        if float(photons) == float(p):
            return i
    raise ValueError(f"photons={photons!r} not in PHOTONS {PHOTONS}")


def clean_counts(images) -> torch.Tensor:
    """Noise-free counts at the reference exposure: LAMBDA_REF * I (float32)."""
    k = LAMBDA_REF * _as_float64(images)
    return torch.from_numpy(k.astype(np.float32))


def simulate(images, photons: float, sigma_read: float, rng: np.random.Generator) -> torch.Tensor:
    """Photon counts (float32 tensor, same shape as ``images``) at light level ``photons``.

    ``images`` are clean intensities in [0, 1] (tensor or array). For ``photons = inf`` the
    clean counts are returned and ``rng`` is not used. Poisson samples for the whole array
    are drawn first, then (if ``sigma_read > 0``) the Gaussian read noise for the whole array.
    """
    _check_level(photons, sigma_read)
    if _is_clean(photons):
        return clean_counts(images)
    lam = float(photons) * _as_float64(images)
    k = rng.poisson(lam).astype(np.float64)
    if sigma_read > 0:
        k = k + rng.normal(0.0, float(sigma_read), size=k.shape)
        k = np.maximum(k, 0.0)
    return torch.from_numpy(k.astype(np.float32))


def noise_rng(dataset: str, split: str, photons: float, sigma_read: float) -> np.random.Generator:
    """The deterministic generator for one (dataset, split, light level, sigma_read) array."""
    if dataset not in DATASET_IDS:
        raise ValueError(f"unknown dataset {dataset!r}")
    if split not in SPLIT_IDS:
        raise ValueError(f"noisy images exist only for splits {tuple(SPLIT_IDS)}, got {split!r}")
    seed = [NOISE_SEED_BASE, DATASET_IDS[dataset], SPLIT_IDS[split], level_index(photons), int(sigma_read)]
    return np.random.default_rng(seed)


def get_lowlight(dataset: str, split: str, photons: float, sigma_read: float = 0
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic low-light counts and labels for a whole split (plan §2.2).

    ``split`` is ``"val"`` or ``"test"`` for noisy levels; clean counts are also available
    for ``"train"`` (training is on clean images, Protocol A).
    """
    _check_level(photons, sigma_read)
    images, labels = get_dataset_numpy(dataset, split)
    if _is_clean(photons):
        counts = clean_counts(images)
    else:
        counts = simulate(images, photons, sigma_read, noise_rng(dataset, split, photons, sigma_read))
    return counts, torch.from_numpy(labels)


def normalize(counts: torch.Tensor, photons: float, mode: str) -> torch.Tensor:
    """Turn counts back into an image in [0, 1].

    fixed:  x = clip(k / LAMBDA_REF, 0, 1)   (camera with fixed settings)
    global: x = clip(k / lambda, 0, 1)       (ideal auto-exposure; lambda = LAMBDA_REF for clean)
    """
    if mode not in NORM_MODES:
        if mode == "local":
            raise ValueError("local adaptation is src.retina.local_adapt (Phase 3), not normalize()")
        raise ValueError(f"unknown norm mode {mode!r}; allowed: {NORM_MODES}")
    if not isinstance(counts, torch.Tensor):
        counts = torch.as_tensor(np.asarray(counts, dtype=np.float32))
    if mode == "fixed":
        lam = float(LAMBDA_REF)
    else:
        lam = float(LAMBDA_REF) if _is_clean(photons) else float(photons)
    return torch.clamp(counts / lam, 0.0, 1.0)


# --------------------------------------------------------------------------- checksums
def array_sha256(x) -> str:
    """SHA-256 of a float32, C-contiguous array (shape is included in the hash)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def checksum_key(dataset: str, split: str, photons: float, sigma_read: float) -> str:
    p = "inf" if _is_clean(photons) else str(int(photons))
    return f"{dataset}/{split}/p{p}/r{int(sigma_read)}"


def all_levels() -> Iterable[tuple[float, int]]:
    """Every (photons, sigma_read) pair that is evaluated: clean only at sigma_read 0 (15 pairs)."""
    for p in PHOTONS:
        for r in SIGMA_READ:
            if _is_clean(p) and r != 0:
                continue
            yield p, r


def compute_checksums(datasets: Iterable[str], splits: Iterable[str] = ("val", "test")) -> dict[str, str]:
    """SHA-256 of every (dataset, split, photons, sigma_read) counts array, plus labels."""
    out: dict[str, str] = {}
    for ds in datasets:
        for split in splits:
            images, labels = get_dataset_numpy(ds, split)
            out[f"{ds}/{split}/labels"] = hashlib.sha256(labels.astype(np.int64).tobytes()).hexdigest()
            for p, r in all_levels():
                if _is_clean(p):
                    counts = clean_counts(images)
                else:
                    counts = simulate(images, p, r, noise_rng(ds, split, p, r))
                out[checksum_key(ds, split, p, r)] = array_sha256(counts)
    return out
