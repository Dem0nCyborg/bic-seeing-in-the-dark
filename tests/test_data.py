"""Dataset tests. Split-index logic runs on CI; tests marked ``data`` need the downloads."""
import math

import numpy as np
import pytest
import torch

from src.data import SPLITS_DIR, get_dataset, make_val_indices, to_unit_float
from src.lowlight import get_lowlight, normalize

SIZES = {"mnist": (54000, 6000, 10000, 28), "fmnist": (54000, 6000, 10000, 28),
         "cifar10g": (45000, 5000, 10000, 32)}


def test_val_indices_deterministic_and_sized():
    a, b = make_val_indices(60000), make_val_indices(60000)
    assert np.array_equal(a, b) and len(a) == 6000 and len(np.unique(a)) == 6000
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 60000
    assert len(make_val_indices(50000)) == 5000


@pytest.mark.parametrize("name,n", [("mnist", 60000), ("fmnist", 60000), ("cifar10g", 50000)])
def test_committed_split_files_match_seed_42(name, n):
    path = SPLITS_DIR / f"{name}_val_idx.npy"
    assert path.exists(), f"{path} must be committed"
    assert np.array_equal(np.load(path), make_val_indices(n))


def test_to_unit_float_gray_and_mono():
    rgb = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    rgb[0, ..., 0] = 255
    rgb[1] = 255
    g = to_unit_float(rgb, "cifar10g")
    assert g.shape == (2, 1, 4, 4) and g.dtype == np.float32
    assert np.allclose(g[0], 0.2989) and np.allclose(g[1], 0.9999)
    m = to_unit_float(np.full((1, 28, 28), 255, dtype=np.uint8), "mnist")
    assert m.shape == (1, 1, 28, 28) and (m == 1).all()


@pytest.mark.data
@pytest.mark.parametrize("name", list(SIZES))
def test_split_sizes_and_ranges(name):
    n_tr, n_va, n_te, hw = SIZES[name]
    for split, n in (("train", n_tr), ("val", n_va), ("test", n_te)):
        x, y = get_dataset(name, split)
        assert x.shape == (n, 1, hw, hw), (split, x.shape)  # CIFAR has 1 channel
        assert x.dtype == torch.float32 and y.dtype == torch.int64 and y.shape == (n,)
        assert x.min() >= 0 and x.max() <= 1
        assert x.max() > 0.9  # not accidentally normalized / rescaled
        assert set(torch.unique(y).tolist()) == set(range(10))


@pytest.mark.data
@pytest.mark.parametrize("name", list(SIZES))
def test_train_and_val_are_disjoint_and_complete(name):
    xtr, _ = get_dataset(name, "train")
    xva, _ = get_dataset(name, "val")
    assert len(xtr) + len(xva) == {"mnist": 60000, "fmnist": 60000, "cifar10g": 50000}[name]
    # exact-duplicate images can exist in the raw data, so compare a hash of the first few
    tr = {hash(xtr[i].numpy().tobytes()) for i in range(200)}
    va = {hash(xva[i].numpy().tobytes()) for i in range(200)}
    assert len(tr & va) <= 1


@pytest.mark.data
def test_get_lowlight_is_deterministic_and_noisier_in_the_dark():
    a, ya = get_lowlight("mnist", "test", 3, 0)
    b, yb = get_lowlight("mnist", "test", 3, 0)
    assert torch.equal(a, b) and torch.equal(ya, yb)
    clean, _ = get_lowlight("mnist", "test", math.inf, 0)
    x_clean = normalize(clean, math.inf, "global")
    err = {p: (normalize(get_lowlight("mnist", "test", p, 0)[0], p, "global") - x_clean).abs().mean().item()
           for p in (1000, 100, 10, 1)}
    assert err[1000] < err[100] < err[10] < err[1]
