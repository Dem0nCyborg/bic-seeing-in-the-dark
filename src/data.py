"""Dataset loading and train / validation / test splits (plan §3.4, Phase 1).

``get_dataset(name, split)`` returns float32 images ``[N, 1, H, W]`` in [0, 1] and int64
labels ``[N]``. No mean/std normalization is applied anywhere.

All pixel conversions are done in NumPy with plain element-wise operations, so the
images are bit-identical on every machine (the low-light noise checksums depend on it).
CIFAR-10 is converted to grayscale with the ITU-R 601-2 luma weights that torchvision's
``Grayscale`` uses: L = 0.2989 R + 0.587 G + 0.114 B.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .utils import CONFIG_DIR, DATASETS, REPO_ROOT

DATA_ROOT = Path(os.environ.get("BIC_DATA_ROOT", REPO_ROOT / "data"))
SPLITS_DIR = CONFIG_DIR / "splits"

DATASET_IDS = {"mnist": 0, "fmnist": 1, "cifar10g": 2}
SPLIT_SEED = 42
VAL_FRACTION = 0.1
SPLITS = ("train", "val", "test")
GRAY_WEIGHTS = (0.2989, 0.587, 0.114)  # torchvision rgb_to_grayscale (ITU-R 601-2 luma)

_TV_CLASS = {"mnist": "MNIST", "fmnist": "FashionMNIST", "cifar10g": "CIFAR10"}


def _check_name(name: str) -> None:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; allowed: {DATASETS}")


@lru_cache(maxsize=6)
def _load_raw(name: str, train: bool, download: bool) -> tuple[np.ndarray, np.ndarray]:
    """Official torchvision split as (uint8 images, int64 labels)."""
    import torchvision

    cls = getattr(torchvision.datasets, _TV_CLASS[name])
    try:
        ds = cls(str(DATA_ROOT), train=train, download=download)
    except RuntimeError as e:  # dataset not found and download=False
        raise RuntimeError(
            f"{name} not found under {DATA_ROOT}. Run once with download=True, e.g.\n"
            f"  python -c \"from src.data import download_all; download_all()\""
        ) from e
    data = ds.data
    images = data.numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
    targets = ds.targets
    labels = targets.numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
    return images, labels.astype(np.int64)


def to_unit_float(images_u8: np.ndarray, name: str) -> np.ndarray:
    """uint8 images -> float32 [N, 1, H, W] in [0, 1] (deterministic NumPy arithmetic)."""
    if name == "cifar10g":
        # [N, H, W, 3] uint8 -> luma in float64, then scale to [0, 1]
        rgb = images_u8.astype(np.float64)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        gray = GRAY_WEIGHTS[0] * r + GRAY_WEIGHTS[1] * g + GRAY_WEIGHTS[2] * b
        x = (gray / 255.0).astype(np.float32)
    else:
        x = images_u8.astype(np.float32) / np.float32(255.0)
    x = np.clip(x, 0.0, 1.0)
    return np.ascontiguousarray(x[:, None, :, :])


def make_val_indices(n_train_official: int, seed: int = SPLIT_SEED,
                     fraction: float = VAL_FRACTION) -> np.ndarray:
    """Sorted validation indices into the official training set (same for every training seed)."""
    n_val = int(round(fraction * n_train_official))
    perm = np.random.default_rng(seed).permutation(n_train_official)
    return np.sort(perm[:n_val]).astype(np.int64)


def val_indices(name: str, n_train_official: int) -> np.ndarray:
    """Load the committed split file, or create it on first use."""
    _check_name(name)
    path = SPLITS_DIR / f"{name}_val_idx.npy"
    expected = make_val_indices(n_train_official)
    if path.exists():
        idx = np.load(path)
        if not np.array_equal(idx, expected):
            raise RuntimeError(f"{path} does not match split seed {SPLIT_SEED}; do not edit split files")
        return idx
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, expected)
    return expected


def get_dataset_numpy(name: str, split: str, download: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Same as ``get_dataset`` but returns NumPy arrays (used by the low-light simulator)."""
    _check_name(name)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; allowed: {SPLITS}")
    if split == "test":
        images_u8, labels = _load_raw(name, False, download)
    else:
        images_u8, labels = _load_raw(name, True, download)
        vidx = val_indices(name, len(labels))
        if split == "val":
            sel = vidx
        else:
            mask = np.ones(len(labels), dtype=bool)
            mask[vidx] = False
            sel = np.flatnonzero(mask)
        images_u8, labels = images_u8[sel], labels[sel]
    return to_unit_float(images_u8, name), labels.copy()


def get_dataset(name: str, split: str, download: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Images float32 [N, 1, H, W] in [0, 1] and labels int64 [N] (plan §3.4)."""
    x, y = get_dataset_numpy(name, split, download=download)
    return torch.from_numpy(x), torch.from_numpy(y)


def download_all() -> None:
    """Download all three datasets (train and test) into DATA_ROOT and create the split files."""
    for name in DATASETS:
        for train in (True, False):
            _load_raw(name, train, True)
        get_dataset_numpy(name, "val")
        print(f"{name}: ok")
